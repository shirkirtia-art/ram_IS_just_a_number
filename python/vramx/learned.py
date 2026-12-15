"""[EXPERIMENTAL] Learned and decomposition-based weight compression research module.

Isolated behind explicit opt-in (`enable_experimental=True`). Evaluated empirically on
genuinely trained neural network weights rather than synthetic macro-tile placeholders.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch

from .quantization import (
    dequantize_fp8,
    dequantize_int8,
    dequantize_nf4,
    measure_reconstruction_error,
    quantize_fp8,
    quantize_int8,
    quantize_nf4,
)


def _require_experimental(enable_experimental: bool) -> None:
    if not enable_experimental:
        raise PermissionError(
            "Learned weight compression is EXPERIMENTAL and lossy. "
            "Pass enable_experimental=True explicitly to opt in."
        )


@dataclass
class LearnedCompressedWeight:
    method: str
    orig_shape: Tuple[int, ...]
    orig_dtype: str
    orig_bytes: int
    compressed_bytes: int
    payload: Dict[str, Any]

    @property
    def ratio_vs_fp32(self) -> float:
        fp32_bytes = int(math.prod(self.orig_shape)) * 4
        return float(fp32_bytes) / max(1.0, float(self.compressed_bytes))

    @property
    def ratio_vs_orig(self) -> float:
        return float(self.orig_bytes) / max(1.0, float(self.compressed_bytes))


class CodebookVQCompressor:
    """[EXPERIMENTAL] K-means vector quantization over 2-element sub-vectors (4-bit indices = 16 centroids)."""

    def __init__(self, *, num_centroids: int = 16, subvec_dim: int = 2, iters: int = 12, enable_experimental: bool = False) -> None:
        _require_experimental(enable_experimental)
        if num_centroids != 16:
            raise ValueError("Pack format currently uses 4-bit (16-centroid) VQ")
        self.num_centroids = int(num_centroids)
        self.subvec_dim = int(subvec_dim)
        self.iters = int(iters)

    @torch.no_grad()
    def compress(self, weight: torch.Tensor) -> LearnedCompressedWeight:
        orig_bytes = int(weight.numel() * weight.element_size())
        flat = weight.detach().float().reshape(-1)
        pad = (-flat.numel()) % self.subvec_dim
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)])
        vecs = flat.view(-1, self.subvec_dim)  # [N_v, D]

        # Subsample for deterministic centroid initialization and fast k-means fit
        n_v = vecs.shape[0]
        step = max(1, n_v // 4096)
        sample = vecs[::step]
        perm = torch.linspace(0, sample.shape[0] - 1, self.num_centroids, device=vecs.device).long()
        # Sort sample norms slightly so centroids spread across dynamic range
        norms = sample.norm(dim=-1)
        order = torch.argsort(norms)
        centroids = sample[order[perm]].clone()

        for _ in range(self.iters):
            dists = torch.cdist(sample, centroids)
            assign = torch.argmin(dists, dim=-1)
            for k in range(self.num_centroids):
                mask = assign == k
                if mask.any():
                    centroids[k] = sample[mask].mean(dim=0)

        # Final batched assignment in chunks so large matrices stay VRAM-bounded
        indices = torch.empty(n_v, dtype=torch.uint8, device=vecs.device)
        chunk = 16384
        for i in range(0, n_v, chunk):
            d = torch.cdist(vecs[i : i + chunk], centroids)
            indices[i : i + chunk] = torch.argmin(d, dim=-1).to(torch.uint8)

        # Pack 2x 4-bit indices per byte
        pad_idx = indices.numel() % 2
        idx_even = torch.cat([indices, torch.zeros(1, dtype=torch.uint8, device=indices.device)]) if pad_idx else indices
        hi = idx_even[0::2] & 0x0F
        lo = idx_even[1::2] & 0x0F
        packed = (hi << 4) | lo
        centroids_f16 = centroids.half()

        comp_bytes = int(packed.numel() + centroids_f16.numel() * 2 + 16)
        return LearnedCompressedWeight(
            method="codebook_vq_4bit",
            orig_shape=tuple(int(s) for s in weight.shape),
            orig_dtype=str(weight.dtype).replace("torch.", ""),
            orig_bytes=orig_bytes,
            compressed_bytes=comp_bytes,
            payload={
                "packed": packed,
                "centroids": centroids_f16,
                "n_vecs": n_v,
                "pad_elems": pad,
            },
        )

    @torch.no_grad()
    def decompress(self, item: LearnedCompressedWeight) -> torch.Tensor:
        packed = item.payload["packed"]
        centroids = item.payload["centroids"].float()
        n_vecs = int(item.payload["n_vecs"])
        pad_elems = int(item.payload["pad_elems"])

        hi = (packed >> 4) & 0x0F
        lo = packed & 0x0F
        idx = torch.stack([hi, lo], dim=-1).reshape(-1)[:n_vecs].long()
        flat = centroids[idx].reshape(-1)
        if pad_elems:
            flat = flat[:-pad_elems]
        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        dt = dtype_map.get(item.orig_dtype, torch.float32)
        return flat.view(item.orig_shape).to(dt)


class LowRankSVDCompressor:
    """[EXPERIMENTAL] Truncated SVD low-rank weight approximation stored in FP16 factors."""

    def __init__(self, *, rank_ratio: float = 0.25, enable_experimental: bool = False) -> None:
        _require_experimental(enable_experimental)
        self.rank_ratio = float(rank_ratio)

    @torch.no_grad()
    def compress(self, weight: torch.Tensor) -> LearnedCompressedWeight:
        if weight.ndim != 2:
            raise ValueError("LowRankSVDCompressor requires a 2D weight matrix")
        orig_bytes = int(weight.numel() * weight.element_size())
        m, n = weight.shape
        max_r = min(m, n)
        r = max(4, min(max_r, int(round(max_r * self.rank_ratio))))
        u, s, vh = torch.linalg.svd(weight.detach().float(), full_matrices=False)
        sqrt_s = torch.sqrt(s[:r]).unsqueeze(0)
        u_fac = (u[:, :r] * sqrt_s).half()
        vh_fac = (sqrt_s.T * vh[:r, :]).half()
        comp_bytes = int(u_fac.numel() * 2 + vh_fac.numel() * 2)
        return LearnedCompressedWeight(
            method=f"low_rank_svd_r{r}",
            orig_shape=tuple(int(x) for x in weight.shape),
            orig_dtype=str(weight.dtype).replace("torch.", ""),
            orig_bytes=orig_bytes,
            compressed_bytes=comp_bytes,
            payload={"u_fac": u_fac, "vh_fac": vh_fac},
        )

    @torch.no_grad()
    def decompress(self, item: LearnedCompressedWeight) -> torch.Tensor:
        out = item.payload["u_fac"].float() @ item.payload["vh_fac"].float()
        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        return out.to(dtype_map.get(item.orig_dtype, torch.float32))


class SharedBasisTileCompressor:
    """[EXPERIMENTAL] Real-weight Shared-Basis Macro-Tile evaluator (conceptually related to shared_basis_1t.cuh).

    Normalized tiles of shape (tile_dim x tile_dim) are matched via cosine correlation against
    a learned FP16 tile basis bank of `num_bases` entries; per-tile mean, scale, and uint8 basis ID
    are stored instead of raw tile values.
    """

    def __init__(self, *, tile_dim: int = 16, num_bases: int = 32, enable_experimental: bool = False) -> None:
        _require_experimental(enable_experimental)
        self.tile_dim = int(tile_dim)
        self.num_bases = int(num_bases)

    @torch.no_grad()
    def compress(self, weight: torch.Tensor) -> LearnedCompressedWeight:
        if weight.ndim != 2:
            raise ValueError("SharedBasisTileCompressor requires a 2D weight matrix")
        orig_bytes = int(weight.numel() * weight.element_size())
        m, n = weight.shape
        td = self.tile_dim
        pm = (-m) % td
        pn = (-n) % td
        w = weight.detach().float()
        if pm or pn:
            w = torch.nn.functional.pad(w, (0, pn, 0, pm))
        mp, np_ = w.shape
        tiles = w.view(mp // td, td, np_ // td, td).permute(0, 2, 1, 3).reshape(-1, td * td)

        means = tiles.mean(dim=-1, keepdim=True)
        centered = tiles - means
        scales = centered.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        unit_tiles = centered / scales

        n_t = unit_tiles.shape[0]
        k = min(self.num_bases, n_t)
        step = max(1, n_t // 512)
        sample = unit_tiles[::step]
        idx_init = torch.linspace(0, sample.shape[0] - 1, k, device=w.device).long()
        bases = sample[idx_init].clone()

        for _ in range(10):
            sims = sample @ bases.T
            best = torch.argmax(sims, dim=-1)
            for b in range(k):
                mask = best == b
                if mask.any():
                    cand = sample[mask].mean(dim=0)
                    bases[b] = cand / cand.norm().clamp_min(1e-8)

        sims_all = unit_tiles @ bases.T
        best_all = torch.argmax(sims_all, dim=-1)
        basis_ids = best_all.to(torch.uint8)
        # Re-project optimal affine magnitude per tile onto chosen unit basis
        chosen = bases[best_all]
        proj_scale = (centered * chosen).sum(dim=-1).half()
        means_f16 = means.squeeze(-1).half()
        bases_f16 = bases.half()

        comp_bytes = int(
            bases_f16.numel() * 2 + basis_ids.numel() * 1 + proj_scale.numel() * 2 + means_f16.numel() * 2
        )
        return LearnedCompressedWeight(
            method="shared_basis_tile",
            orig_shape=(m, n),
            orig_dtype=str(weight.dtype).replace("torch.", ""),
            orig_bytes=orig_bytes,
            compressed_bytes=comp_bytes,
            payload={
                "bases": bases_f16,
                "basis_ids": basis_ids,
                "scales": proj_scale,
                "means": means_f16,
                "mp": mp,
                "np": np_,
            },
        )

    @torch.no_grad()
    def decompress(self, item: LearnedCompressedWeight) -> torch.Tensor:
        td = self.tile_dim
        bases = item.payload["bases"].float()
        ids = item.payload["basis_ids"].long()
        scales = item.payload["scales"].float().unsqueeze(-1)
        means = item.payload["means"].float().unsqueeze(-1)
        mp = int(item.payload["mp"])
        np_ = int(item.payload["np"])

        recon_tiles = bases[ids] * scales + means
        grid = recon_tiles.view(mp // td, np_ // td, td, td).permute(0, 2, 1, 3).reshape(mp, np_)
        m, n = item.orig_shape
        out = grid[:m, :n]
        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        return out.to(dtype_map.get(item.orig_dtype, torch.float32))


def evaluate_weight_compressors_on_tensor(
    weight: torch.Tensor, *, enable_experimental: bool = False
) -> List[Dict[str, Any]]:
    """Compare deterministic quantization + experimental learned compressors on one weight matrix."""
    _require_experimental(enable_experimental)
    results: List[Dict[str, Any]] = []
    fp32_bytes = int(weight.numel()) * 4
    w_orig = weight.detach()

    # 1. Deterministic INT8 per-block
    q8 = quantize_int8(w_orig, group_size=64)
    d8 = dequantize_int8(q8)
    e8 = measure_reconstruction_error(w_orig, d8)
    b8 = q8.compressed_bytes
    results.append({"method": "int8_per_block", "bytes": b8, "ratio_vs_fp32": fp32_bytes / b8, **e8})

    # 2. Deterministic NF4 grouped
    q4 = quantize_nf4(w_orig, group_size=64)
    d4 = dequantize_nf4(q4)
    e4 = measure_reconstruction_error(w_orig, d4)
    b4 = q4.compressed_bytes
    results.append({"method": "nf4_grouped", "bytes": b4, "ratio_vs_fp32": fp32_bytes / b4, **e4})

    # 3. Deterministic FP8 E4M3 (if supported)
    try:
        qf8 = quantize_fp8(w_orig)
        df8 = dequantize_fp8(qf8)
        ef8 = measure_reconstruction_error(w_orig, df8)
        bf8 = qf8.compressed_bytes
        results.append({"method": "fp8_e4m3", "bytes": bf8, "ratio_vs_fp32": fp32_bytes / bf8, **ef8})
    except RuntimeError:
        pass

    # 4. Experimental Codebook VQ 4-bit
    vq = CodebookVQCompressor(num_centroids=16, subvec_dim=2, iters=12, enable_experimental=True)
    cvq = vq.compress(w_orig)
    dvq = vq.decompress(cvq)
    evq = measure_reconstruction_error(w_orig, dvq)
    results.append({"method": cvq.method, "bytes": cvq.compressed_bytes, "ratio_vs_fp32": cvq.ratio_vs_fp32, **evq})

    # 5. Experimental Low-Rank SVD (rank_ratio=0.25)
    svd = LowRankSVDCompressor(rank_ratio=0.25, enable_experimental=True)
    csvd = svd.compress(w_orig)
    dsvd = svd.decompress(csvd)
    esvd = measure_reconstruction_error(w_orig, dsvd)
    results.append({"method": csvd.method, "bytes": csvd.compressed_bytes, "ratio_vs_fp32": csvd.ratio_vs_fp32, **esvd})

    # 6. Experimental Shared-Basis Macro-Tile
    sb = SharedBasisTileCompressor(tile_dim=16, num_bases=32, enable_experimental=True)
    csb = sb.compress(w_orig)
    dsb = sb.decompress(csb)
    esb = measure_reconstruction_error(w_orig, dsb)
    results.append({"method": csb.method, "bytes": csb.compressed_bytes, "ratio_vs_fp32": csb.ratio_vs_fp32, **esb})

    return results
