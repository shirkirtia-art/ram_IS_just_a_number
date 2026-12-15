#!/usr/bin/env python3
"""Dual-Model Residency Switching Experiment on a 4 GB GPU (RTX 2050).

Runs two distinct pretrained Hugging Face CausalLM models:
  - Model A: HuggingFaceTB/SmolLM2-135M (LlamaForCausalLM, 134.52M params, fp16)
  - Model B: Qwen/Qwen2.5-0.5B          (Qwen2ForCausalLM, 494.03M params, fp16)

Demonstrates repeated bidirectional switching without losing application state
(weights, tied embeddings, rotary buffers, multi-turn VramxDynamicCache / PagedKVCache,
and ongoing conversation history) under two storage regimes:
  1. Warm Host RAM switching  (GPU Zone 1 <-> Zone 3 Pinned Host RAM, 10 restores / 11 switches)
  2. Cold NVMe SSD switching  (GPU Zone 1 <-> Zone 4 NVMe SSD VXZ4, 6 restores / 7 switches)

Compares against uninterrupted Native PyTorch single-model sessions and naive
dual-resident GPU loading, measuring all 8 requested metrics honestly.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import safetensors
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from benchmarks.regression_runner import (  # noqa: E402
    _driver_version,
    _git_branch,
    _git_dirty_code,
    _git_head,
    compute_source_tree_sha256,
)
from vramx.controller import UnifiedMemoryController  # noqa: E402
from vramx.integrations.huggingface import (  # noqa: E402
    VramxDynamicCache,
    VramxHFAdapter,
    _import_transformers,
    load_causal_lm,
)
from vramx.metadata import MemoryTier  # noqa: E402

_tf = _import_transformers()
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402

MODEL_A_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_B_ID = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
OUT_PATH = ROOT / "benchmarks" / "dual_model_switching_results.json"

PROMPTS_A: Tuple[str, ...] = (
    "Explain how GPU virtual memory paging prevents out-of-memory crashes:",
    "\nNow summarize the role of pinned host RAM in three concise points:",
    "\nCompare Zstd NVMe SSD swapping against recomputation:",
    "\nDescribe how multi-turn KV caches preserve conversation state:",
    "\nList two key invariants needed before evicting an active model:",
    "\nFinally, conclude in one sentence why residency switching matters:",
)

PROMPTS_B: Tuple[str, ...] = (
    "Write a concise technical overview of transformer key-value caching during autoregressive decoding:",
    "\nNow explain grouped-query attention and why it reduces KV footprint:",
    "\nNext, explain how dynamic tiering splits recent vs cold context tokens:",
    "\nExplain what must be preserved when swapping a live LLM off VRAM:",
    "\nSummarize CRC32 verification benefits for NVMe checkpoint frames:",
    "\nGive a short closing summary on 4 GB edge GPU serving:",
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(DEVICE)


def _proc_rss_mib() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 ** 2)


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except Exception:
        return -1


def _vram_snapshot() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {
            "allocated_mib": 0.0,
            "reserved_mib": 0.0,
            "peak_allocated_mib": 0.0,
            "peak_reserved_mib": 0.0,
            "driver_used_mib": 0.0,
            "driver_free_mib": 0.0,
        }
    free_b, total_b = torch.cuda.mem_get_info(DEVICE)
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(DEVICE) / (1024.0 ** 2), 3),
        "reserved_mib": round(torch.cuda.memory_reserved(DEVICE) / (1024.0 ** 2), 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(DEVICE) / (1024.0 ** 2), 3),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(DEVICE) / (1024.0 ** 2), 3),
        "driver_used_mib": round((total_b - free_b) / (1024.0 ** 2), 3),
        "driver_free_mib": round(free_b / (1024.0 ** 2), 3),
    }


def _summary_stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    s = sorted(vals)
    p95_idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return {
        "count": len(s),
        "min": round(s[0], 3),
        "median": round(statistics.median(s), 3),
        "p95": round(s[p95_idx], 3),
        "max": round(s[-1], 3),
        "mean": round(statistics.mean(s), 3),
        "std": round(statistics.pstdev(s) if len(s) > 1 else 0.0, 3),
    }


def _kl_div(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    p_log = F.log_softmax(p_logits.float(), dim=-1)
    q_log = F.log_softmax(q_logits.float(), dim=-1)
    return float((p_log.exp() * (p_log - q_log)).sum(dim=-1).mean().item())


def _run_native_reference(
    model_id: str, prompts: Tuple[str, ...], *, num_turns: int, max_new_tokens: int
) -> Dict[str, Any]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, local_files_only=True, use_kernels=False
    ).to(DEVICE)
    model.eval()
    _sync()
    init_load_ms = (time.perf_counter() - t_load0) * 1000.0

    cache = DynamicCache()
    cur_seq: Optional[torch.Tensor] = None
    turn_tokens: List[List[int]] = []
    turn_kv_lens: List[int] = []

    with torch.no_grad():
        for t_idx in range(num_turns):
            if t_idx == 0:
                inp = tok(prompts[t_idx], return_tensors="pt")["input_ids"].to(DEVICE)
            else:
                assert cur_seq is not None
                f_ids = tok(prompts[t_idx], return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
                inp = torch.cat([cur_seq, f_ids], dim=1)
            cur_seq = model.generate(
                inp, cache=cache, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
            )
            _sync()
            turn_tokens.append(cur_seq[0].detach().cpu().tolist())
            turn_kv_lens.append(int(cache.get_seq_length(0)))

        probe_ids = tok(prompts[0], return_tensors="pt")["input_ids"].to(DEVICE)
        final_logits = model(probe_ids, use_cache=False).logits.detach().cpu()

    vram_snap = _vram_snapshot()
    n_params = int(sum(p.numel() for p in model.parameters()))
    param_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 2)
    revision = str(getattr(model.config, "_commit_hash", None) or "")
    if not revision:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            ref_file = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
            if ref_file.exists():
                revision = ref_file.read_text(encoding="utf-8").strip()
        except Exception:
            revision = ""
    revision = revision or "local_cache"
    arch = str(type(model).__name__)

    del cache, cur_seq, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "architecture": arch,
        "revision": revision,
        "dtype": "float16",
        "params": n_params,
        "param_mib": round(param_mib, 3),
        "init_load_ms": round(init_load_ms, 3),
        "vram": vram_snap,
        "turn_tokens": turn_tokens,
        "turn_kv_lens": turn_kv_lens,
        "final_logits": final_logits,
        "final_text": tok.decode(turn_tokens[-1], skip_special_tokens=True),
    }


def _measure_naive_dual_resident() -> Dict[str, Any]:
    """Measure VRAM if both models stay resident on GPU simultaneously (unswitched baseline)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)

    t0 = time.perf_counter()
    ma = AutoModelForCausalLM.from_pretrained(
        MODEL_A_ID, dtype=torch.float16, local_files_only=True, use_kernels=False
    ).to(DEVICE)
    mb = AutoModelForCausalLM.from_pretrained(
        MODEL_B_ID, dtype=torch.float16, local_files_only=True, use_kernels=False
    ).to(DEVICE)
    ta = AutoTokenizer.from_pretrained(MODEL_A_ID, local_files_only=True)
    tb = AutoTokenizer.from_pretrained(MODEL_B_ID, local_files_only=True)
    ca, cb = DynamicCache(), DynamicCache()
    pa = ta(PROMPTS_A[0], return_tensors="pt")["input_ids"].to(DEVICE)
    pb = tb(PROMPTS_B[0], return_tensors="pt")["input_ids"].to(DEVICE)
    with torch.no_grad():
        _ = ma.generate(pa, cache=ca, max_new_tokens=16, do_sample=False, use_cache=True)
        _ = mb.generate(pb, cache=cb, max_new_tokens=16, do_sample=False, use_cache=True)
    _sync()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    snap = _vram_snapshot()

    del ma, mb, ca, cb, pa, pb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"init_both_ms": round(dt_ms, 3), "vram": snap}


def _run_switching_protocol(
    *,
    name: str,
    target_tier: MemoryTier,
    num_turns_per_model: int,
    max_new_tokens: int,
    ref_a: Dict[str, Any],
    ref_b: Dict[str, Any],
    min_ssd_bytes: int,
) -> Dict[str, Any]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)

    base_rss_mib = _proc_rss_mib()
    base_fds = _open_fd_count()
    base_alloc_mib = torch.cuda.memory_allocated(DEVICE) / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
    base_reserved_mib = torch.cuda.memory_reserved(DEVICE) / (1024.0 ** 2) if torch.cuda.is_available() else 0.0

    ctrl = UnifiedMemoryController(
        zone1_budget_bytes=2048 * (1024 ** 2),
        zone2_budget_bytes=512 * (1024 ** 2),
        host_budget_bytes=4096 * (1024 ** 2),
        ssd_budget_bytes=8192 * (1024 ** 2),
        min_ssd_bytes=min_ssd_bytes,
    )

    events: List[Dict[str, Any]] = []
    peak_rss_mib = base_rss_mib
    peak_ram_zone3_mib = 0.0
    peak_ram_pinned_cached_mib = 0.0
    peak_ssd_mib = 0.0
    all_token_parity = True
    all_kv_len_parity = True
    switches_completed = 0

    tok_a = AutoTokenizer.from_pretrained(MODEL_A_ID, local_files_only=True)
    tok_b = AutoTokenizer.from_pretrained(MODEL_B_ID, local_files_only=True)
    for tk in (tok_a, tok_b):
        if tk.pad_token_id is None and tk.eos_token_id is not None:
            tk.pad_token = tk.eos_token

    try:
        # 1. Initial load & Turn 0 of Model A
        t_la0 = time.perf_counter()
        adapter_a, _ = load_causal_lm(
            MODEL_A_ID,
            torch_dtype=torch.float16,
            local_files_only=True,
            controller=ctrl,
            enabled=True,
            device=DEVICE,
            recent_kv_tokens=32,
            warm_kv_tokens=128,
            kv_block_size=16,
        )
        adapter_a.model.eval()
        _sync()
        init_load_a_ms = (time.perf_counter() - t_la0) * 1000.0

        kv_a = adapter_a.make_kv_cache()
        seq_a = tok_a(PROMPTS_A[0], return_tensors="pt")["input_ids"].to(DEVICE)
        with torch.no_grad():
            seq_a = adapter_a.generate(
                seq_a, kv_cache=kv_a, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
            )
        _sync()
        toks_a0 = seq_a[0].detach().cpu().tolist()
        kv_len_a0 = int(kv_a.get_seq_length(0))
        match_a0 = (toks_a0 == ref_a["turn_tokens"][0])
        all_token_parity &= match_a0
        all_kv_len_parity &= (kv_len_a0 == ref_a["turn_kv_lens"][0])
        vram_a0 = _vram_snapshot()

        # Suspend Model A -> Initial Load Model B -> Turn 0 of Model B
        s1 = adapter_a.suspend(target_tier, kv_caches=[kv_a])
        vram_post_suspend_a0 = _vram_snapshot()
        st_post_sa0 = ctrl.stats()
        rss_post_sa0 = _proc_rss_mib()
        peak_rss_mib = max(peak_rss_mib, rss_post_sa0)
        peak_ram_zone3_mib = max(peak_ram_zone3_mib, st_post_sa0["zone_used_bytes"]["zone3_host_ram"] / (1024.0 ** 2))
        peak_ram_pinned_cached_mib = max(peak_ram_pinned_cached_mib, st_post_sa0["pinned_pool_cached_bytes"] / (1024.0 ** 2))
        ssd_file_mib = (os.path.getsize(ctrl.disk_store.path) / (1024.0 ** 2)) if os.path.exists(ctrl.disk_store.path) else 0.0
        peak_ssd_mib = max(peak_ssd_mib, st_post_sa0["ssd_peak_used_bytes"] / (1024.0 ** 2), ssd_file_mib)

        t_lb0 = time.perf_counter()
        adapter_b, _ = load_causal_lm(
            MODEL_B_ID,
            torch_dtype=torch.float16,
            local_files_only=True,
            controller=ctrl,
            enabled=True,
            device=DEVICE,
            recent_kv_tokens=32,
            warm_kv_tokens=128,
            kv_block_size=16,
        )
        adapter_b.model.eval()
        _sync()
        init_load_b_ms = (time.perf_counter() - t_lb0) * 1000.0

        kv_b = adapter_b.make_kv_cache()
        seq_b = tok_b(PROMPTS_B[0], return_tensors="pt")["input_ids"].to(DEVICE)
        with torch.no_grad():
            seq_b = adapter_b.generate(
                seq_b, kv_cache=kv_b, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
            )
        _sync()
        toks_b0 = seq_b[0].detach().cpu().tolist()
        kv_len_b0 = int(kv_b.get_seq_length(0))
        match_b0 = (toks_b0 == ref_b["turn_tokens"][0])
        all_token_parity &= match_b0
        all_kv_len_parity &= (kv_len_b0 == ref_b["turn_kv_lens"][0])
        switches_completed += 1

        events.append({
            "switch_idx": 1,
            "kind": "init_switch_A_to_B",
            "from_model": "A:SmolLM2-135M",
            "to_model": "B:Qwen2.5-0.5B",
            "suspend_ms": round(s1["suspend_ms"], 3),
            "restore_or_init_ms": round(init_load_b_ms, 3),
            "total_switch_ms": round(s1["suspend_ms"] + init_load_b_ms, 3),
            "d2h_mib": round(s1["d2h_bytes_delta"] / (1024.0 ** 2), 3),
            "h2d_mib": 0.0,
            "ssd_write_mib": round(s1["ssd_write_bytes_delta"] / (1024.0 ** 2), 3),
            "ssd_read_mib": 0.0,
            "vram_after_suspend_alloc_mib": vram_post_suspend_a0["allocated_mib"],
            "vram_after_suspend_reserved_mib": vram_post_suspend_a0["reserved_mib"],
            "vram_after_suspend_driver_mib": vram_post_suspend_a0["driver_used_mib"],
            "vram_active_to_alloc_mib": _vram_snapshot()["allocated_mib"],
            "vram_active_to_reserved_mib": _vram_snapshot()["reserved_mib"],
            "ram_zone3_mib": round(st_post_sa0["zone_used_bytes"]["zone3_host_ram"] / (1024.0 ** 2), 3),
            "ssd_used_mib": round(ctrl.disk_store.used_bytes / (1024.0 ** 2), 3),
            "rss_delta_mib": round(rss_post_sa0 - base_rss_mib, 3),
            "token_parity": match_b0,
            "kv_seq_len": kv_len_b0,
        })

        # Track application state turns per model (Turn 1..num_turns_per_model-1)
        turn_a = 1
        turn_b = 1
        active = "B"

        # Repeated bidirectional switching: alternate until both models finish all turns
        while turn_a < num_turns_per_model or turn_b < num_turns_per_model:
            switches_completed += 1
            if active == "B":
                # Switch B -> A
                s_res = adapter_b.suspend(target_tier, kv_caches=[kv_b])
                vram_after_susp = _vram_snapshot()
                st_susp = ctrl.stats()
                rss_susp = _proc_rss_mib()
                peak_rss_mib = max(peak_rss_mib, rss_susp)
                peak_ram_zone3_mib = max(peak_ram_zone3_mib, st_susp["zone_used_bytes"]["zone3_host_ram"] / (1024.0 ** 2))
                peak_ram_pinned_cached_mib = max(peak_ram_pinned_cached_mib, st_susp["pinned_pool_cached_bytes"] / (1024.0 ** 2))
                ssd_file_mib = (os.path.getsize(ctrl.disk_store.path) / (1024.0 ** 2)) if os.path.exists(ctrl.disk_store.path) else 0.0
                peak_ssd_mib = max(peak_ssd_mib, st_susp["ssd_peak_used_bytes"] / (1024.0 ** 2), ssd_file_mib)

                r_res = adapter_a.resume(kv_caches=[kv_a])
                st_post_res = ctrl.stats()
                peak_ram_pinned_cached_mib = max(
                    peak_ram_pinned_cached_mib, st_post_res["pinned_pool_cached_bytes"] / (1024.0 ** 2)
                )
                kv_restored_len = int(kv_a.get_seq_length(0))
                assert kv_restored_len == ref_a["turn_kv_lens"][turn_a - 1], (
                    f"KV len lost across switch! got {kv_restored_len} != {ref_a['turn_kv_lens'][turn_a - 1]}"
                )

                f_ids = tok_a(PROMPTS_A[turn_a], return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
                inp_a = torch.cat([seq_a, f_ids], dim=1)
                with torch.no_grad():
                    seq_a = adapter_a.generate(
                        inp_a, kv_cache=kv_a, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
                    )
                _sync()
                cur_toks = seq_a[0].detach().cpu().tolist()
                tok_ok = (cur_toks == ref_a["turn_tokens"][turn_a])
                kv_ok = (int(kv_a.get_seq_length(0)) == ref_a["turn_kv_lens"][turn_a])
                all_token_parity &= tok_ok
                all_kv_len_parity &= kv_ok
                vram_act = _vram_snapshot()

                events.append({
                    "switch_idx": switches_completed,
                    "kind": "restore_B_to_A",
                    "from_model": "B:Qwen2.5-0.5B",
                    "to_model": "A:SmolLM2-135M",
                    "turn_idx": turn_a,
                    "suspend_ms": round(s_res["suspend_ms"], 3),
                    "restore_ms": round(r_res["restore_ms"], 3),
                    "total_switch_ms": round(s_res["suspend_ms"] + r_res["restore_ms"], 3),
                    "d2h_mib": round(s_res["d2h_bytes_delta"] / (1024.0 ** 2), 3),
                    "h2d_mib": round(r_res["h2d_bytes_delta"] / (1024.0 ** 2), 3),
                    "ssd_write_mib": round(s_res["ssd_write_bytes_delta"] / (1024.0 ** 2), 3),
                    "ssd_read_mib": round(r_res["ssd_read_bytes_delta"] / (1024.0 ** 2), 3),
                    "vram_after_suspend_alloc_mib": vram_after_susp["allocated_mib"],
                    "vram_after_suspend_reserved_mib": vram_after_susp["reserved_mib"],
                    "vram_after_suspend_driver_mib": vram_after_susp["driver_used_mib"],
                    "vram_active_to_alloc_mib": vram_act["allocated_mib"],
                    "vram_active_to_reserved_mib": vram_act["reserved_mib"],
                    "ram_zone3_after_suspend_mib": round(st_susp["zone_used_bytes"]["zone3_host_ram"] / (1024.0 ** 2), 3),
                    "ssd_used_after_suspend_mib": round(ctrl.disk_store.used_bytes / (1024.0 ** 2), 3),
                    "rss_delta_mib": round(rss_susp - base_rss_mib, 3),
                    "token_parity": tok_ok,
                    "kv_len_parity": kv_ok,
                    "kv_seq_len": int(kv_a.get_seq_length(0)),
                })
                turn_a += 1
                active = "A"
            else:
                # Switch A -> B
                s_res = adapter_a.suspend(target_tier, kv_caches=[kv_a])
                vram_after_susp = _vram_snapshot()
                st_susp = ctrl.stats()
                rss_susp = _proc_rss_mib()
                peak_rss_mib = max(peak_rss_mib, rss_susp)
                peak_ram_zone3_mib = max(peak_ram_zone3_mib, st_susp["zone_used_bytes"]["zone3_host_ram"] / (1024.0 ** 2))
                peak_ram_pinned_cached_mib = max(peak_ram_pinned_cached_mib, st_susp["pinned_pool_cached_bytes"] / (1024.0 ** 2))
                ssd_file_mib = (os.path.getsize(ctrl.disk_store.path) / (1024.0 ** 2)) if os.path.exists(ctrl.disk_store.path) else 0.0
                peak_ssd_mib = max(peak_ssd_mib, st_susp["ssd_peak_used_bytes"] / (1024.0 ** 2), ssd_file_mib)

                r_res = adapter_b.resume(kv_caches=[kv_b])
                st_post_res = ctrl.stats()
                peak_ram_pinned_cached_mib = max(
                    peak_ram_pinned_cached_mib, st_post_res["pinned_pool_cached_bytes"] / (1024.0 ** 2)
                )
                kv_restored_len = int(kv_b.get_seq_length(0))
                assert kv_restored_len == ref_b["turn_kv_lens"][turn_b - 1], (
                    f"KV len lost across switch! got {kv_restored_len} != {ref_b['turn_kv_lens'][turn_b - 1]}"
                )

                f_ids = tok_b(PROMPTS_B[turn_b], return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
                inp_b = torch.cat([seq_b, f_ids], dim=1)
                with torch.no_grad():
                    seq_b = adapter_b.generate(
                        inp_b, kv_cache=kv_b, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
                    )
                _sync()
                cur_toks = seq_b[0].detach().cpu().tolist()
                tok_ok = (cur_toks == ref_b["turn_tokens"][turn_b])
                kv_ok = (int(kv_b.get_seq_length(0)) == ref_b["turn_kv_lens"][turn_b])
                all_token_parity &= tok_ok
                all_kv_len_parity &= kv_ok
                vram_act = _vram_snapshot()

                events.append({
                    "switch_idx": switches_completed,
                    "kind": "restore_A_to_B",
                    "from_model": "A:SmolLM2-135M",
                    "to_model": "B:Qwen2.5-0.5B",
                    "turn_idx": turn_b,
                    "suspend_ms": round(s_res["suspend_ms"], 3),
                    "restore_ms": round(r_res["restore_ms"], 3),
                    "total_switch_ms": round(s_res["suspend_ms"] + r_res["restore_ms"], 3),
                    "d2h_mib": round(s_res["d2h_bytes_delta"] / (1024.0 ** 2), 3),
                    "h2d_mib": round(r_res["h2d_bytes_delta"] / (1024.0 ** 2), 3),
                    "ssd_write_mib": round(s_res["ssd_write_bytes_delta"] / (1024.0 ** 2), 3),
                    "ssd_read_mib": round(r_res["ssd_read_bytes_delta"] / (1024.0 ** 2), 3),
                    "vram_after_suspend_alloc_mib": vram_after_susp["allocated_mib"],
                    "vram_after_suspend_reserved_mib": vram_after_susp["reserved_mib"],
                    "vram_after_suspend_driver_mib": vram_after_susp["driver_used_mib"],
                    "vram_active_to_alloc_mib": vram_act["allocated_mib"],
                    "vram_active_to_reserved_mib": vram_act["reserved_mib"],
                    "ram_zone3_after_suspend_mib": round(st_susp["zone_used_bytes"]["zone3_host_ram"] / (1024.0 ** 2), 3),
                    "ssd_used_after_suspend_mib": round(ctrl.disk_store.used_bytes / (1024.0 ** 2), 3),
                    "rss_delta_mib": round(rss_susp - base_rss_mib, 3),
                    "token_parity": tok_ok,
                    "kv_len_parity": kv_ok,
                    "kv_seq_len": int(kv_b.get_seq_length(0)),
                })
                turn_b += 1
                active = "B"

        # Final forward logits parity for both models after all switches
        if active == "A":
            with torch.no_grad():
                logits_a = adapter_a(tok_a(PROMPTS_A[0], return_tensors="pt")["input_ids"].to(DEVICE), use_cache=False).logits.detach().cpu()
            adapter_a.suspend(target_tier, kv_caches=[kv_a])
            adapter_b.resume(kv_caches=[kv_b])
            with torch.no_grad():
                logits_b = adapter_b(tok_b(PROMPTS_B[0], return_tensors="pt")["input_ids"].to(DEVICE), use_cache=False).logits.detach().cpu()
        else:
            with torch.no_grad():
                logits_b = adapter_b(tok_b(PROMPTS_B[0], return_tensors="pt")["input_ids"].to(DEVICE), use_cache=False).logits.detach().cpu()
            adapter_b.suspend(target_tier, kv_caches=[kv_b])
            adapter_a.resume(kv_caches=[kv_a])
            with torch.no_grad():
                logits_a = adapter_a(tok_a(PROMPTS_A[0], return_tensors="pt")["input_ids"].to(DEVICE), use_cache=False).logits.detach().cpu()

        max_logit_diff_a = float((logits_a - ref_a["final_logits"]).abs().max().item())
        cos_a = float(F.cosine_similarity(logits_a.double(), ref_a["final_logits"].double(), dim=-1).mean().item())
        kl_a = _kl_div(ref_a["final_logits"], logits_a)

        max_logit_diff_b = float((logits_b - ref_b["final_logits"]).abs().max().item())
        cos_b = float(F.cosine_similarity(logits_b.double(), ref_b["final_logits"].double(), dim=-1).mean().item())
        kl_b = _kl_div(ref_b["final_logits"], logits_b)

        tied_a_preserved = (
            adapter_a.model.model.embed_tokens.weight.data_ptr() == adapter_a.model.lm_head.weight.data_ptr()
        )
        tied_b_preserved = (
            adapter_b.model.model.embed_tokens.weight.data_ptr() == adapter_b.model.lm_head.weight.data_ptr()
        )

        final_vram = _vram_snapshot()
        final_ctrl_stats = ctrl.stats()
        final_rss_mib = _proc_rss_mib()
        ssd_path = ctrl.disk_store.path
        kv_summary_a = kv_a.memory_stats()
        kv_summary_b = kv_b.memory_stats()

        # Cleanup check (delete wrappers + models after closing so GPU tensors release cleanly)
        del seq_a, seq_b, logits_a, logits_b, kv_a, kv_b
        adapter_a.close()
        adapter_b.close()
        del adapter_a, adapter_b
        ctrl.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        post_close_alloc_mib = torch.cuda.memory_allocated(DEVICE) / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
        post_close_reserved_mib = torch.cuda.memory_reserved(DEVICE) / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
        post_close_fds = _open_fd_count()

        restore_a_evts = [e for e in events if e["kind"] == "restore_B_to_A"]
        restore_b_evts = [e for e in events if e["kind"] == "restore_A_to_B"]

        return {
            "protocol": name,
            "target_tier": target_tier.value,
            "cache_conditions": (
                "OS page-cache warm weights; switch #2 pays one-time cold cudaHostAlloc host-pinning, switches #3-#11 reuse warm PinnedHostPool slabs."
                if target_tier == MemoryTier.ZONE3_HOST_RAM
                else "OS page-cache warm weights; cold per-switch NVMe Zstd compress+CRC32+pwrite / pread+CRC32+decompress via Zone4DiskStore (min_ssd_bytes=0)."
            ),
            "total_switches": len(events),
            "restore_cycles": len(restore_a_evts) + len(restore_b_evts),
            "turns_per_model": num_turns_per_model,
            "initial_load_a_ms": round(init_load_a_ms, 3),
            "initial_load_b_ms": round(init_load_b_ms, 3),
            "kv_final_mib": {
                "model_a_logical_mib": round(kv_summary_a["kv_logical_mib"], 3),
                "model_b_logical_mib": round(kv_summary_b["kv_logical_mib"], 3),
            },
            "vram": {
                "model_a_active_alloc_mib": vram_a0["allocated_mib"],
                "model_a_active_reserved_mib": vram_a0["reserved_mib"],
                "peak_allocated_mib": final_vram["peak_allocated_mib"],
                "peak_reserved_mib": final_vram["peak_reserved_mib"],
                "post_suspend_a_alloc_mib_stats": _summary_stats(
                    [vram_post_suspend_a0["allocated_mib"]] + [e["vram_after_suspend_alloc_mib"] for e in restore_b_evts]
                ),
                "post_suspend_a_reserved_mib_stats": _summary_stats(
                    [vram_post_suspend_a0["reserved_mib"]] + [e["vram_after_suspend_reserved_mib"] for e in restore_b_evts]
                ),
                "post_suspend_b_alloc_mib_stats": _summary_stats(
                    [e["vram_after_suspend_alloc_mib"] for e in restore_a_evts]
                ),
                "post_suspend_b_reserved_mib_stats": _summary_stats(
                    [e["vram_after_suspend_reserved_mib"] for e in restore_a_evts]
                ),
                "post_close_alloc_delta_mib": round(post_close_alloc_mib - base_alloc_mib, 4),
                "post_close_reserved_delta_mib": round(post_close_reserved_mib - base_reserved_mib, 4),
            },
            "ram_and_ssd": {
                "peak_ram_zone3_mib": round(peak_ram_zone3_mib, 3),
                "peak_pinned_pool_cached_mib": round(peak_ram_pinned_cached_mib, 3),
                "pinned_pool_allocs": int(final_ctrl_stats["pinned_pool_allocs"]),
                "pinned_pool_reuses": int(final_ctrl_stats["pinned_pool_reuses"]),
                "peak_rss_delta_mib": round(peak_rss_mib - base_rss_mib, 3),
                "final_rss_delta_mib": round(final_rss_mib - base_rss_mib, 3),
                "peak_ssd_used_mib": round(peak_ssd_mib, 3),
                "ssd_cleanup_unlinked": not os.path.exists(ssd_path),
            },
            "timings_ms": {
                "switch_a_to_b_suspend_a": _summary_stats([s1["suspend_ms"]] + [e["suspend_ms"] for e in restore_b_evts]),
                "switch_b_to_a_suspend_b": _summary_stats([e["suspend_ms"] for e in restore_a_evts]),
                "restore_a": _summary_stats([e["restore_ms"] for e in restore_a_evts]),
                "restore_b": _summary_stats([e["restore_ms"] for e in restore_b_evts]),
                "total_switch_to_a": _summary_stats([e["total_switch_ms"] for e in restore_a_evts]),
                "total_switch_to_b": _summary_stats([e["total_switch_ms"] for e in restore_b_evts]),
            },
            "bytes_transferred": {
                "total_d2h_mib": round(final_ctrl_stats["d2h_bytes"] / (1024.0 ** 2), 3),
                "total_h2d_mib": round(final_ctrl_stats["h2d_bytes"] / (1024.0 ** 2), 3),
                "total_ssd_write_mib": round(final_ctrl_stats["ssd_write_bytes"] / (1024.0 ** 2), 3),
                "total_ssd_read_mib": round(final_ctrl_stats["ssd_read_bytes"] / (1024.0 ** 2), 3),
                "ssd_write_ops": int(final_ctrl_stats["ssd_write_ops"]),
                "ssd_read_ops": int(final_ctrl_stats["ssd_read_ops"]),
                "codec_counts": final_ctrl_stats["codecs"]["codec_counts"],
                "codec_overall_ratio": round(float(final_ctrl_stats["codecs"]["overall_compression_ratio"]), 4),
            },
            "correctness": {
                "all_turns_exact_token_parity": all_token_parity,
                "all_turns_exact_kv_len_parity": all_kv_len_parity,
                "tied_weights_preserved_a": tied_a_preserved,
                "tied_weights_preserved_b": tied_b_preserved,
                "model_a_max_abs_logit_diff": round(max_logit_diff_a, 7),
                "model_a_logits_cos_sim": round(cos_a, 7),
                "model_a_logits_kl": round(kl_a, 9),
                "model_b_max_abs_logit_diff": round(max_logit_diff_b, 7),
                "model_b_logits_cos_sim": round(cos_b, 7),
                "model_b_logits_kl": round(kl_b, 9),
                "ssd_io_errors": int(final_ctrl_stats["ssd_io_errors"]),
                "ssd_corrupt_reads": int(final_ctrl_stats["ssd_corrupt_reads"]),
                "rollbacks": int(final_ctrl_stats["rollbacks"]),
            },
            "stability": {
                "fd_delta_after_close": int(post_close_fds - base_fds) if (base_fds >= 0 and post_close_fds >= 0) else 0,
                "early_switch_to_a_ms": restore_a_evts[0]["total_switch_ms"] if restore_a_evts else 0.0,
                "late_switch_to_a_ms": restore_a_evts[-1]["total_switch_ms"] if restore_a_evts else 0.0,
                "early_switch_to_b_ms": restore_b_evts[0]["total_switch_ms"] if restore_b_evts else 0.0,
                "late_switch_to_b_ms": restore_b_evts[-1]["total_switch_ms"] if restore_b_evts else 0.0,
            },
            "switch_log": events,
        }
    except Exception:
        ctrl.close()
        raise


def _run_cap_worker(mode: str, cap_frac: float) -> int:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(cap_frac, 0)
    cap_mib = (
        torch.cuda.get_device_properties(0).total_memory * cap_frac / (1024.0 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )
    if mode == "native":
        try:
            _ = _measure_naive_dual_resident()
            print(json.dumps({"mode": "native", "cap_mib": round(cap_mib, 1), "status": "PASS"}))
            return 0
        except Exception as exc:
            print(json.dumps({"mode": "native", "cap_mib": round(cap_mib, 1), "status": "OOM", "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"}))
            return 0
    else:
        ref_a = _run_native_reference(MODEL_A_ID, PROMPTS_A, num_turns=2, max_new_tokens=8)
        ref_b = _run_native_reference(MODEL_B_ID, PROMPTS_B, num_turns=2, max_new_tokens=8)
        res = _run_switching_protocol(
            name="capped_host_ram_zone3",
            target_tier=MemoryTier.ZONE3_HOST_RAM,
            num_turns_per_model=2,
            max_new_tokens=8,
            ref_a=ref_a,
            ref_b=ref_b,
            min_ssd_bytes=16384,
        )
        ok = bool(res["correctness"]["all_turns_exact_token_parity"] and res["vram"]["post_close_alloc_delta_mib"] < 0.05)
        print(json.dumps({
            "mode": "vramx_switch",
            "cap_mib": round(cap_mib, 1),
            "status": "PASS" if ok else "FAIL",
            "peak_allocated_mib": res["vram"]["peak_allocated_mib"],
            "token_parity": res["correctness"]["all_turns_exact_token_parity"],
        }))
        return 0


def _run_test_suite_record() -> Dict[str, Any]:
    import re

    suites = (
        "tests/test_model_switching.py",
        "tests/test_vramx_ai.py",
        "tests/stress_four_tiers.py",
        "tests/test_multi_gpu_and_capacities.py",
        "tests/test_long_run_leaks.py",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python")
    results: List[Dict[str, Any]] = []
    tot_ran = tot_failed = tot_skipped = 0
    for rel in suites:
        proc = subprocess.run(
            [sys.executable, str(ROOT / rel)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        txt = proc.stdout + "\n" + proc.stderr
        m_ran = re.search(r"Ran (\d+) tests? in", txt)
        ran = int(m_ran.group(1)) if m_ran else 0
        m_skip = re.search(r"skipped=(\d+)", txt)
        skipped = int(m_skip.group(1)) if m_skip else 0
        m_fail = re.search(r"failures=(\d+)", txt)
        m_err = re.search(r"errors=(\d+)", txt)
        failed = (int(m_fail.group(1)) if m_fail else 0) + (int(m_err.group(1)) if m_err else 0)
        if proc.returncode != 0 and failed == 0:
            failed = 1
        skipped_lines = [ln.strip() for ln in txt.splitlines() if "... skipped " in ln]
        tot_ran += ran
        tot_failed += failed
        tot_skipped += skipped
        results.append({
            "suite": rel,
            "exit_code": proc.returncode,
            "ran": ran,
            "passed": max(0, ran - failed - skipped),
            "failed_or_errored": failed,
            "skipped": skipped,
            "skipped_details": skipped_lines,
        })
    return {
        "total_ran": tot_ran,
        "total_passed": max(0, tot_ran - tot_failed - tot_skipped),
        "total_failed": tot_failed,
        "total_skipped": tot_skipped,
        "suites": results,
    }


def _run_tight_cap_comparison(cap_frac: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {"cap_fraction": cap_frac}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python")
    for mode in ("native", "vramx"):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-cap-mode", mode, "--worker-cap-frac", str(cap_frac)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        out[mode] = json.loads(lines[-1]) if lines else {"status": "ERROR", "rc": proc.returncode, "stderr": proc.stderr[-300:]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-model GPU residency switching benchmark")
    ap.add_argument("--host-turns", type=int, default=6, help="Conversation turns per model in Host RAM protocol (6 => 10 restores)")
    ap.add_argument("--ssd-turns", type=int, default=4, help="Conversation turns per model in NVMe SSD protocol (4 => 6 restores)")
    ap.add_argument("--max-new-tokens", type=int, default=16, help="Tokens generated per conversation turn")
    ap.add_argument("--cap-fraction", type=float, default=0.30, help="Tight VRAM cap fraction comparing Native dual-resident vs VRAMX switching")
    ap.add_argument("--record-tests", action="store_true", help="Also run and record all 5 unit/stress/capacity/leak test suites")
    ap.add_argument("--worker-cap-mode", choices=("native", "vramx"), default=None)
    ap.add_argument("--worker-cap-frac", type=float, default=0.30)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    if args.worker_cap_mode is not None:
        return _run_cap_worker(args.worker_cap_mode, args.worker_cap_frac)

    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    free_vram_start_mib = (torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
    vm = psutil.virtual_memory()
    tmp_disk = shutil.disk_usage("/tmp")
    print(f"[Dual-Model Experiment] Device={DEVICE} ({props.name if props else 'CPU'}, {props.total_memory / (1024**2):.1f} MiB)")

    print("\n--- Step 1: Uninterrupted Native References & Dual-Resident Baseline ---")
    ref_a = _run_native_reference(MODEL_A_ID, PROMPTS_A, num_turns=args.host_turns, max_new_tokens=args.max_new_tokens)
    ref_b = _run_native_reference(MODEL_B_ID, PROMPTS_B, num_turns=args.host_turns, max_new_tokens=args.max_new_tokens)
    dual_nat = _measure_naive_dual_resident()
    print(f"Native A ({MODEL_A_ID}, rev={ref_a['revision'][:10]}): params={ref_a['params']:,}, weights={ref_a['param_mib']:.2f} MiB, init={ref_a['init_load_ms']:.1f} ms, peakVRAM={ref_a['vram']['peak_allocated_mib']:.2f} MiB")
    print(f"Native B ({MODEL_B_ID}, rev={ref_b['revision'][:10]}): params={ref_b['params']:,}, weights={ref_b['param_mib']:.2f} MiB, init={ref_b['init_load_ms']:.1f} ms, peakVRAM={ref_b['vram']['peak_allocated_mib']:.2f} MiB")
    print(f"Naive Dual-Resident A+B Native: peakVRAM={dual_nat['vram']['peak_allocated_mib']:.2f} MiB (reserved={dual_nat['vram']['peak_reserved_mib']:.2f} MiB, driver={dual_nat['vram']['driver_used_mib']:.1f} MiB)")

    print(f"\n--- Step 2: Protocol 1 — Warm Host RAM Residency Switching ({args.host_turns} turns/model) ---")
    res_host = _run_switching_protocol(
        name="warm_host_ram_zone3",
        target_tier=MemoryTier.ZONE3_HOST_RAM,
        num_turns_per_model=args.host_turns,
        max_new_tokens=args.max_new_tokens,
        ref_a=ref_a,
        ref_b=ref_b,
        min_ssd_bytes=16384,
    )

    print(f"\n--- Step 3: Protocol 2 — Cold NVMe SSD Residency Switching ({args.ssd_turns} turns/model) ---")
    res_ssd = _run_switching_protocol(
        name="cold_nvme_ssd_zone4",
        target_tier=MemoryTier.ZONE4_SSD,
        num_turns_per_model=args.ssd_turns,
        max_new_tokens=args.max_new_tokens,
        ref_a=ref_a,
        ref_b=ref_b,
        min_ssd_bytes=0,
    )

    print(f"\n--- Step 4: Tight VRAM Cap ({args.cap_fraction:.0%}) Dual-Resident Native vs VRAMX Switching ---")
    cap_cmp = _run_tight_cap_comparison(args.cap_fraction)
    print(f"Tight Cap Comparison ({cap_cmp['native'].get('cap_mib', 0)} MiB budget): Native={cap_cmp['native'].get('status')} vs VRAMX={cap_cmp['vramx'].get('status')} (peak={cap_cmp['vramx'].get('peak_allocated_mib')} MiB, parity={cap_cmp['vramx'].get('token_parity')})")

    test_summary = _run_test_suite_record() if args.record_tests else {"recorded": False, "note": "Pass --record-tests to include full test-suite breakdown"}

    dirty_code, dirty_files = _git_dirty_code()
    # Strip large raw tensors and token arrays from ref before JSON serialization
    ref_summary = {
        "model_a": {k: v for k, v in ref_a.items() if k not in ("final_logits", "turn_tokens")},
        "model_b": {k: v for k, v in ref_b.items() if k not in ("final_logits", "turn_tokens")},
        "naive_dual_resident": dual_nat,
    }
    report = {
        "experiment": "dual_model_gpu_residency_switching",
        "provenance": {
            "git_head": _git_head(),
            "git_branch": _git_branch(),
            "git_dirty_code": dirty_code,
            "dirty_code_files": dirty_files,
            "source_tree_sha256": compute_source_tree_sha256(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": "PYTHONPATH=python python3 " + " ".join(sys.argv),
        },
        "environment": {
            "gpu": props.name if props else "CPU",
            "compute_capability": f"{props.major}.{props.minor}" if props else "N/A",
            "vram_total_mib": round(props.total_memory / (1024 ** 2), 1) if props else 0.0,
            "vram_free_start_mib": round(free_vram_start_mib, 1),
            "driver_version": _driver_version(),
            "cuda": torch.version.cuda if torch.cuda.is_available() else "None",
            "pytorch": torch.__version__,
            "transformers": getattr(_tf, "__version__", "unknown"),
            "safetensors": getattr(safetensors, "__version__", "unknown"),
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "system_ram_total_gib": round(vm.total / (1024 ** 3), 2),
            "system_ram_available_start_gib": round(vm.available / (1024 ** 3), 2),
            "tmp_disk_free_gib": round(tmp_disk.free / (1024 ** 3), 2),
        },
        "cache_conditions": {
            "model_loading": "Local Hugging Face SafeTensors cache (local_files_only=True); OS page cache warm from earlier session loads. First native load includes CUDA runtime/cuBLAS context warmup.",
            "host_ram_switching": "Fresh UnifiedMemoryController per protocol; switch #2 pays one-time cold cudaHostAlloc host-memory pinning, switches #3-#11 reuse warm PinnedHostPool slabs.",
            "nvme_ssd_switching": "Fresh UnifiedMemoryController + Zone4DiskStore per protocol (min_ssd_bytes=0); cold per-switch Zstd+CRC32 pwrite/pread against NVMe swap file.",
            "tight_vram_cap": "Fresh isolated CUDA subprocesses enforcing torch.cuda.set_per_process_memory_fraction(0.30).",
        },
        "references": ref_summary,
        "tight_vram_cap_comparison": cap_cmp,
        "protocols": {
            "host_ram": res_host,
            "nvme_ssd": res_ssd,
        },
        "test_suite_results": test_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for tag, res in (("Host RAM (Zone 3)", res_host), ("NVMe SSD (Zone 4)", res_ssd)):
        print(f"\n=== SUMMARY: {tag} ===")
        print(f"  Switches: {res['total_switches']} total ({res['restore_cycles']} warm/cold restores), Turns/model={res['turns_per_model']}")
        print(f"  Init Load: A={res['initial_load_a_ms']:.1f} ms, B={res['initial_load_b_ms']:.1f} ms")
        print(f"  Peak VRAM: {res['vram']['peak_allocated_mib']:.2f} MiB (vs Dual-Resident Native {dual_nat['vram']['peak_allocated_mib']:.2f} MiB)")
        print(f"  Post-Suspend VRAM: A={res['vram']['post_suspend_a_alloc_mib_stats']['median']:.2f} MiB, B={res['vram']['post_suspend_b_alloc_mib_stats']['median']:.2f} MiB")
        print(f"  RAM/SSD Peak: Zone3={res['ram_and_ssd']['peak_ram_zone3_mib']:.2f} MiB, PinnedPool={res['ram_and_ssd']['peak_pinned_pool_cached_mib']:.2f} MiB (allocs={res['ram_and_ssd']['pinned_pool_allocs']}, reuses={res['ram_and_ssd']['pinned_pool_reuses']}), RSS_delta={res['ram_and_ssd']['peak_rss_delta_mib']:.1f} MiB, SSD={res['ram_and_ssd']['peak_ssd_used_mib']:.2f} MiB")
        print(f"  Switch Time (Suspend+Restore median): ->A={res['timings_ms']['total_switch_to_a']['median']:.1f} ms (restore {res['timings_ms']['restore_a']['median']:.1f} ms), ->B={res['timings_ms']['total_switch_to_b']['median']:.1f} ms (restore {res['timings_ms']['restore_b']['median']:.1f} ms)")
        print(f"  Bytes Transferred: D2H={res['bytes_transferred']['total_d2h_mib']:.1f} MiB, H2D={res['bytes_transferred']['total_h2d_mib']:.1f} MiB, SSD_W={res['bytes_transferred']['total_ssd_write_mib']:.1f} MiB, SSD_R={res['bytes_transferred']['total_ssd_read_mib']:.1f} MiB")
        c = res["correctness"]
        print(f"  Correctness: token_parity={c['all_turns_exact_token_parity']}, kv_len_parity={c['all_turns_exact_kv_len_parity']}, A_max_diff={c['model_a_max_abs_logit_diff']}, B_max_diff={c['model_b_max_abs_logit_diff']}, KL=({c['model_a_logits_kl']}, {c['model_b_logits_kl']})")
        s = res["stability"]
        print(f"  Stability: post_close_vram_delta={res['vram']['post_close_alloc_delta_mib']} MiB, fd_delta={s['fd_delta_after_close']}, drift A={s['early_switch_to_a_ms']}->{s['late_switch_to_a_ms']} ms, B={s['early_switch_to_b_ms']}->{s['late_switch_to_b_ms']} ms")

    ok = (
        res_host["correctness"]["all_turns_exact_token_parity"]
        and res_host["correctness"]["all_turns_exact_kv_len_parity"]
        and res_ssd["correctness"]["all_turns_exact_token_parity"]
        and res_ssd["correctness"]["all_turns_exact_kv_len_parity"]
        and res_host["vram"]["post_close_alloc_delta_mib"] < 0.05
        and res_ssd["vram"]["post_close_alloc_delta_mib"] < 0.05
        and cap_cmp.get("vramx", {}).get("status") == "PASS"
        and (not args.record_tests or test_summary.get("total_failed", 1) == 0)
    )
    if args.record_tests:
        print(f"\nTest Suites: ran={test_summary['total_ran']}, passed={test_summary['total_passed']}, failed={test_summary['total_failed']}, skipped={test_summary['total_skipped']}")
    print(f"\nSaved full JSON report to {args.out}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
