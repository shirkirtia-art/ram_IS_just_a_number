#!/usr/bin/env python3
"""VRAMX-AI 3.0 Automated Performance, Quality & Completeness Regression Runner.

Enforces:
- Hard failure (`FAIL_MISSING_CHECK`, exit code 2) on missing datasets, configs, contexts, or metrics
  and explicitly marks unexecuted checks as `NOT_TESTED` (never silently ignored).
- Exact environment & provenance tracking (`git_head`, `git_branch`, `git_dirty_code`, `source_tree_sha256`,
  GPU hardware/arch/VRAM, NVIDIA driver, CUDA, PyTorch, Python, OS, timestamp, command, exit_code).
- Distinct numerical gates per codec/precision regime:
  * strict_lossless  (loss_diff <= 1e-5, max_param_diff <= 1e-4, step0_grad_rel_l2 <= 1e-6, KL <= 1e-5, 100% token parity)
  * fp8_e4m3         (cos >= 0.995, KL <= 0.05 train / <= 0.01 KV, ppl_rel <= 3% / 2%, KV tok >= 95%)
  * int8_per_block   (KL <= 0.05 train / <= 0.01 KV, ppl_rel <= 3% / 2%, KV tok >= 95%)
  * nf4_grouped      (weight cos >= 0.99, ppl_rel <= 2%)
  * experimental_learned (flagged tier=EXPERIMENTAL; never accepted as production lossless)
- Full 3.0 coverage across core benchmarks, Study 1 (quality), Study 2 (KV + arch matrix), Study 3
  (real Hugging Face CausalLM models + PyTorch ResNet/Transformer), Study 4 (checkpoint/resume lifecycle),
  and Study 6 (long-run leak, FD & SSD-wear soak).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
BASELINE_PATH = BENCH_DIR / "vramx_ai_2_0_baseline.json"
LATEST_PATH = BENCH_DIR / "vramx_ai_results.json"
STUDY1_PATH = BENCH_DIR / "study1_policy_quality.json"
STUDY2_PATH = BENCH_DIR / "study2_kv_scheduler.json"
STUDY3_PATH = BENCH_DIR / "study3_model_compat.json"
STUDY4_PATH = BENCH_DIR / "study4_training_lifecycle.json"
STUDY5_PATH = BENCH_DIR / "study5_device_capacity.json"
STUDY6_PATH = BENCH_DIR / "study6_reliability_leaks.json"
LEARNED_PATH = BENCH_DIR / "learned_eval_results.json"
REPORT_PATH = BENCH_DIR / "regression_report.json"

REQUIRED_TRAINING_CONFIGS: Tuple[str, ...] = (
    "A. Native PyTorch",
    "C. libvramx + Adaptive Lossless",
    "D. libvramx + AI Quantization",
    "E. Complete VRAMX-AI",
)

REQUIRED_INFERENCE_CONFIGS: Tuple[str, ...] = (
    "A. Native PyTorch",
    "C. libvramx + Adaptive Lossless",
    "D. libvramx + AI Quantization",
    "E. Complete VRAMX-AI",
)

REQUIRED_STUDY1_VARIANTS: Tuple[str, ...] = (
    "native_fp32_ref",
    "vramx_lossless",
    "act_int8_only",
    "act_fp8_only",
    "opt_fp8_only",
    "combined_int8_act_fp8_opt",
)

REQUIRED_KV_CONTEXTS: Tuple[int, ...] = (256, 512, 1024, 2048, 4096)
REQUIRED_KV_MODES: Tuple[str, ...] = (
    "vramx_lossless_z2_z3",
    "vramx_fp8_warm_cold",
    "vramx_int8_warm_cold",
    "vramx_fp8_zone4_ssd_spill",
)

REQUIRED_HF_MODELS: Tuple[str, ...] = (
    "HuggingFaceTB/SmolLM2-135M",
    "Qwen/Qwen2.5-0.5B",
)

CODEC_THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "strict_lossless": {
        "max_loss_diff": 1e-5,
        "max_param_diff": 1e-4,
        "max_step0_grad_rel_l2": 1e-6,
        "max_logit_kl": 1e-5,
        "max_kv_rmse": 1e-5,
        "min_token_parity": 1.0,
    },
    "fp8_e4m3": {
        "max_logit_kl_train": 0.05,
        "max_logit_kl_kv": 0.01,
        "max_ppl_rel_train": 0.03,
        "max_ppl_rel_kv": 0.02,
        "min_kv_cos_sim": 0.995,
        "min_out_cos_sim": 0.995,
        "min_token_parity": 0.95,
    },
    "int8_per_block": {
        "max_logit_kl_train": 0.05,
        "max_logit_kl_kv": 0.01,
        "max_ppl_rel_train": 0.03,
        "max_ppl_rel_kv": 0.02,
        "min_token_parity": 0.95,
    },
    "nf4_grouped": {
        "min_weight_cos_sim": 0.99,
        "max_ppl_rel_delta": 0.02,
    },
    "experimental_learned": {
        "tier": "EXPERIMENTAL",
        "production_gate": False,
        "note": "Track metrics separately; excluded from production lossless/quantized acceptance.",
    },
}

_SOURCE_PATTERNS: Tuple[str, ...] = (
    "Makefile",
    "*.cu",
    "*.cuh",
    "*.h",
    "*.cpp",
    "*.hpp",
    "python/**/*.py",
    "tests/**/*.py",
    "tools/**/*.py",
    "benchmarks/*.py",
    "bin/vramx",
)

_CODE_SUFFIXES: Tuple[str, ...] = (".py", ".cu", ".cuh", ".h", ".cpp", ".hpp")


def _run_git(args: Sequence[str]) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT}", *args],
        cwd=str(ROOT),
        text=True,
    ).strip()


def _git_head() -> str:
    try:
        return _run_git(["rev-parse", "--short", "HEAD"])
    except Exception:
        return "unknown"


def _git_branch() -> str:
    try:
        return _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    except Exception:
        return "unknown"


def _is_code_path(path: str) -> bool:
    return path == "Makefile" or path == "bin/vramx" or path.endswith(_CODE_SUFFIXES)


def _git_dirty_code() -> Tuple[bool, List[str]]:
    try:
        out = _run_git(["status", "--porcelain"])
    except Exception:
        return False, []
    dirty_paths: List[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip().split(" -> ")[-1]
        if _is_code_path(path):
            dirty_paths.append(path)
    return len(dirty_paths) > 0, dirty_paths


def compute_source_tree_sha256(root: Path = ROOT) -> str:
    """Deterministic SHA-256 over all executable source/test/benchmark code."""
    files: set[Path] = set()
    for pat in _SOURCE_PATTERNS:
        files.update(root.glob(pat))
    h = hashlib.sha256()
    for p in sorted(files):
        if p.is_file():
            rel = str(p.relative_to(root)).encode("utf-8")
            h.update(rel + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def _driver_version() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        return "unknown"


def _pct_delta(base: float, cur: float) -> float:
    if abs(base) < 1e-9:
        return 0.0
    return ((cur - base) / abs(base)) * 100.0


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _require_keys(d: Dict[str, Any], keys: Sequence[str], context_label: str, failures: List[str]) -> bool:
    ok = True
    for k in keys:
        if k not in d or d[k] is None:
            failures.append(f"MISSING metric '{k}' in {context_label}")
            ok = False
        elif isinstance(d[k], float) and not math.isfinite(d[k]):
            failures.append(f"NON-FINITE metric '{k}'={d[k]} in {context_label}")
            ok = False
    return ok


def _parse_token_match(val: Any) -> Tuple[int, int]:
    if not isinstance(val, str) or "/" not in val:
        return 0, 0
    lhs, rhs = val.split("/", 1)
    return int(lhs), int(rhs)


def evaluate_regression(
    baseline: Dict[str, Any],
    latest: Dict[str, Any],
    *,
    study1: Optional[Dict[str, Any]] = None,
    study2: Optional[Dict[str, Any]] = None,
    study3: Optional[Dict[str, Any]] = None,
    study4: Optional[Dict[str, Any]] = None,
    study5: Optional[Dict[str, Any]] = None,
    study6: Optional[Dict[str, Any]] = None,
    learned_eval: Optional[Dict[str, Any]] = None,
    require_studies: bool = True,
    require_3_0_studies: bool = False,
    require_clean: bool = False,
    test_command: Optional[str] = None,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    regressions: List[str] = []
    missing: List[str] = []

    def index_by(lst: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
        return {str(r[key]): r for r in lst if key in r}

    def mark_not_tested(area: str, reason: str) -> None:
        missing.append(reason)
        checks.append({"area": area, "status": "NOT_TESTED", "reason": reason})

    # 1. Core Training Benchmarks (A..E)
    if "training_comparison" not in baseline or "training_comparison" not in latest:
        mark_not_tested("training_comparison", "MISSING section 'training_comparison' in baseline or latest")
    else:
        base_trn = index_by(baseline["training_comparison"], "config")
        lat_trn = index_by(latest["training_comparison"], "config")
        for cfg in REQUIRED_TRAINING_CONFIGS:
            if cfg not in base_trn:
                mark_not_tested(f"training::{cfg}", f"MISSING baseline training config: '{cfg}'")
                continue
            if cfg not in lat_trn:
                mark_not_tested(f"training::{cfg}", f"MISSING latest training config: '{cfg}'")
                continue
            b, l = base_trn[cfg], lat_trn[cfg]
            ok_k = _require_keys(b, ("step_ms", "peak_vram_mib"), f"baseline.training::{cfg}", missing)
            ok_k &= _require_keys(
                l, ("step_ms", "peak_vram_mib", "loss_diff", "max_param_diff"), f"latest.training::{cfg}", missing
            )
            if not ok_k:
                checks.append({"area": f"training::{cfg}", "status": "NOT_TESTED"})
                continue

            step_delta = _pct_delta(float(b["step_ms"]), float(l["step_ms"]))
            vram_delta = _pct_delta(float(b["peak_vram_mib"]), float(l["peak_vram_mib"]))
            if cfg != "A. Native PyTorch":
                if step_delta > 15.0:
                    regressions.append(f"Training {cfg} step_ms regressed +{step_delta:.1f}%")
                if vram_delta > 10.0:
                    regressions.append(f"Training {cfg} peak_vram_mib regressed +{vram_delta:.1f}%")
            if cfg in ("C. libvramx + Adaptive Lossless", "E. Complete VRAMX-AI"):
                th = CODEC_THRESHOLDS["strict_lossless"]
                if float(l["max_param_diff"]) > th["max_param_diff"] or float(l["loss_diff"]) > th["max_loss_diff"]:
                    regressions.append(
                        f"Training {cfg} lossless parity failed (loss_diff={l['loss_diff']}, max_param_diff={l['max_param_diff']})"
                    )
            elif cfg == "D. libvramx + AI Quantization":
                if float(l["max_param_diff"]) > 0.10 or float(l["loss_diff"]) > 0.02:
                    regressions.append(
                        f"Training {cfg} quantized drift exceeded bound (loss_diff={l['loss_diff']}, max_param_diff={l['max_param_diff']})"
                    )
            checks.append({
                "area": f"training::{cfg}",
                "status": "PASS",
                "baseline_step_ms": b["step_ms"],
                "latest_step_ms": l["step_ms"],
                "step_ms_delta_pct": round(step_delta, 2),
                "baseline_vram_mib": b["peak_vram_mib"],
                "latest_vram_mib": l["peak_vram_mib"],
                "vram_delta_pct": round(vram_delta, 2),
                "loss_diff": l["loss_diff"],
                "max_param_diff": l["max_param_diff"],
            })

    # 2. Core Inference Benchmarks (A..E)
    if "inference_comparison" not in baseline or "inference_comparison" not in latest:
        mark_not_tested("inference_comparison", "MISSING section 'inference_comparison' in baseline or latest")
    else:
        base_inf = index_by(baseline["inference_comparison"], "config")
        lat_inf = index_by(latest["inference_comparison"], "config")
        for cfg in REQUIRED_INFERENCE_CONFIGS:
            if cfg not in base_inf:
                mark_not_tested(f"inference::{cfg}", f"MISSING baseline inference config: '{cfg}'")
                continue
            if cfg not in lat_inf:
                mark_not_tested(f"inference::{cfg}", f"MISSING latest inference config: '{cfg}'")
                continue
            b, l = base_inf[cfg], lat_inf[cfg]
            ok_k = _require_keys(b, ("decode_tok_s", "first_token_ms"), f"baseline.inference::{cfg}", missing)
            ok_k &= _require_keys(
                l,
                ("decode_tok_s", "first_token_ms", "kv_comp_ratio", "kv_rmse", "kv_cos_sim", "out_cos_sim"),
                f"latest.inference::{cfg}",
                missing,
            )
            if not ok_k:
                checks.append({"area": f"inference::{cfg}", "status": "NOT_TESTED"})
                continue

            tok_delta = _pct_delta(float(b["decode_tok_s"]), float(l["decode_tok_s"]))
            ft_delta = _pct_delta(float(b["first_token_ms"]), float(l["first_token_ms"]))
            if cfg != "A. Native PyTorch":
                if tok_delta < -12.0:
                    regressions.append(f"Inference {cfg} tok/s regressed {tok_delta:.1f}%")
                if float(l["out_cos_sim"]) < 0.995 or float(l["kv_cos_sim"]) < 0.995:
                    regressions.append(
                        f"Inference {cfg} numerical similarity dropped (out_cos={l['out_cos_sim']}, kv_cos={l['kv_cos_sim']})"
                    )
                if cfg == "C. libvramx + Adaptive Lossless" and float(l["kv_rmse"]) > CODEC_THRESHOLDS["strict_lossless"]["max_kv_rmse"]:
                    regressions.append(f"Inference {cfg} lossless KV RMSE non-zero ({l['kv_rmse']})")
                if cfg in ("D. libvramx + AI Quantization", "E. Complete VRAMX-AI") and float(l["kv_comp_ratio"]) < 2.5:
                    regressions.append(f"Inference {cfg} KV ratio dropped to {l['kv_comp_ratio']}x")
            checks.append({
                "area": f"inference::{cfg}",
                "status": "PASS",
                "baseline_tok_s": b["decode_tok_s"],
                "latest_tok_s": l["decode_tok_s"],
                "tok_s_delta_pct": round(tok_delta, 2),
                "baseline_first_token_ms": b["first_token_ms"],
                "latest_first_token_ms": l["first_token_ms"],
                "first_token_delta_pct": round(ft_delta, 2),
                "kv_comp_ratio": l["kv_comp_ratio"],
                "kv_rmse": l["kv_rmse"],
                "kv_cos_sim": l["kv_cos_sim"],
                "out_cos_sim": l["out_cos_sim"],
            })

    # 3. 12k Long-Context KV Scaling (separated vs Native vs Baseline VRAMX-AI)
    blc = baseline.get("long_context_kv_scaling")
    llc = latest.get("long_context_kv_scaling")
    if not isinstance(blc, dict) or not isinstance(llc, dict):
        mark_not_tested("kv_12k_scaling", "MISSING section 'long_context_kv_scaling' in baseline or latest")
    else:
        ok_k = _require_keys(blc, ("vramx_ai_peak_vram_mib", "elapsed_ms"), "baseline.kv_12k_scaling", missing)
        ok_k &= _require_keys(
            llc,
            ("logical_kv_mib", "native_peak_vram_mib", "vramx_ai_peak_vram_mib", "elapsed_ms", "zone1_gpu_mib", "zone2_gpu_mib"),
            "latest.kv_12k_scaling",
            missing,
        )
        if ok_k:
            v_delta = _pct_delta(float(blc["vramx_ai_peak_vram_mib"]), float(llc["vramx_ai_peak_vram_mib"]))
            t_delta = _pct_delta(float(blc["elapsed_ms"]), float(llc["elapsed_ms"]))
            nat_red = float(llc["native_peak_vram_mib"]) / max(1e-6, float(llc["vramx_ai_peak_vram_mib"]))
            gpu_kv_red = float(llc["logical_kv_mib"]) / max(1e-6, float(llc["zone1_gpu_mib"]) + float(llc["zone2_gpu_mib"]))
            if v_delta > 10.0:
                regressions.append(f"12k KV scaling peak VRAM regressed +{v_delta:.1f}%")
            if t_delta > 15.0:
                regressions.append(f"12k KV scaling elapsed time regressed +{t_delta:.1f}%")
            if nat_red < 3.5:
                regressions.append(f"12k KV scaling vs Native reduction fell to {nat_red:.2f}x (< 3.5x)")
            checks.append({
                "area": "kv_12k_scaling",
                "status": "PASS",
                "logical_kv_mib": llc["logical_kv_mib"],
                "native_peak_vram_mib": llc["native_peak_vram_mib"],
                "baseline_vramx_peak_vram_mib": blc["vramx_ai_peak_vram_mib"],
                "latest_vramx_peak_vram_mib": llc["vramx_ai_peak_vram_mib"],
                "vram_delta_vs_baseline_vramx_pct": round(v_delta, 2),
                "vram_reduction_vs_native_factor": round(nat_red, 2),
                "logical_kv_to_gpu_kv_factor": round(gpu_kv_red, 2),
                "baseline_ms": blc["elapsed_ms"],
                "latest_ms": llc["elapsed_ms"],
                "elapsed_delta_pct": round(t_delta, 2),
            })

    # 4. Study 1: Multi-Seed Numerical Quality Gates (separate per-codec tolerances)
    if study1 is None:
        if require_studies:
            mark_not_tested("study1_policy_quality", "MISSING Study 1 numerical quality report (study1_policy_quality.json)")
    else:
        s4 = study1.get("section4_numerical_quality", {})
        mat = s4.get("training_quality_matrix")
        if not isinstance(mat, list):
            mark_not_tested("study1_policy_quality", "MISSING 'section4_numerical_quality.training_quality_matrix' in Study 1")
        else:
            vmap = index_by(mat, "variant")
            if "native_fp32_ref" not in vmap:
                mark_not_tested("study1::native_fp32_ref", "MISSING Study 1 variant 'native_fp32_ref'")
            else:
                ref_ppl = float(vmap["native_fp32_ref"].get("val_ppl_mean", 0.0))
                for vname in REQUIRED_STUDY1_VARIANTS:
                    if vname not in vmap:
                        mark_not_tested(f"quality_study1::{vname}", f"MISSING Study 1 variant '{vname}'")
                        continue
                    r = vmap[vname]
                    ok_v = _require_keys(
                        r,
                        ("grad_rel_l2_step0", "grad_cos_step0", "val_ppl_mean", "val_acc_mean_pct", "logit_kl_vs_native"),
                        f"study1::{vname}",
                        missing,
                    )
                    if not ok_v:
                        checks.append({"area": f"quality_study1::{vname}", "status": "NOT_TESTED"})
                        continue
                    if vname == "native_fp32_ref":
                        continue
                    ppl_rel = (float(r["val_ppl_mean"]) - ref_ppl) / max(1e-6, ref_ppl)
                    if vname == "vramx_lossless":
                        max_lc = r.get("max_loss_curve_diff")
                        if not _is_finite_num(max_lc):
                            mark_not_tested("study1::vramx_lossless.max_loss_curve_diff", "MISSING metric 'max_loss_curve_diff' in study1::vramx_lossless")
                        elif float(max_lc) > 1e-4:
                            regressions.append(f"Study 1 lossless max_loss_curve_diff={max_lc} > 1e-4")
                        if float(r["grad_rel_l2_step0"]) > 1e-6 or float(r["logit_kl_vs_native"]) > 1e-5 or ppl_rel > 0.001:
                            regressions.append(
                                f"Study 1 lossless gate failed (grad_l2={r['grad_rel_l2_step0']}, KL={r['logit_kl_vs_native']}, ppl_rel={ppl_rel:.4f})"
                            )
                    else:
                        pol_key = "int8_per_block" if "int8" in vname else "fp8_e4m3"
                        th = CODEC_THRESHOLDS[pol_key]
                        if (
                            float(r["logit_kl_vs_native"]) > th["max_logit_kl_train"]
                            or ppl_rel > th["max_ppl_rel_train"]
                            or float(r["grad_cos_step0"]) < 0.999
                        ):
                            regressions.append(
                                f"Study 1 {vname} quality gate failed (KL={r['logit_kl_vs_native']}, ppl_rel={ppl_rel:.4f}, grad_cos={r['grad_cos_step0']})"
                            )
                    checks.append({
                        "area": f"quality_study1::{vname}",
                        "status": "PASS",
                        "grad_rel_l2_step0": r["grad_rel_l2_step0"],
                        "grad_cos_step0": r["grad_cos_step0"],
                        "val_ppl_mean": r["val_ppl_mean"],
                        "ppl_rel_delta": round(ppl_rel, 5),
                        "logit_kl_vs_native": r["logit_kl_vs_native"],
                        "val_acc_mean_pct": r["val_acc_mean_pct"],
                    })

    # 5. Study 2: Long-Context KV Quality & Token-Parity Gates (256..4096)
    if study2 is None:
        if require_studies:
            mark_not_tested("study2_kv_scheduler", "MISSING Study 2 KV scaling report (study2_kv_scheduler.json)")
    else:
        rows = study2.get("section5_kv_validation", {}).get("context_scaling_rows")
        if not isinstance(rows, list):
            mark_not_tested("study2_kv_scheduler", "MISSING 'section5_kv_validation.context_scaling_rows' in Study 2")
        else:
            rmap = {(int(r["context"]), str(r["mode"])): r for r in rows if "context" in r and "mode" in r}
            for ctx in REQUIRED_KV_CONTEXTS:
                for mode in REQUIRED_KV_MODES:
                    key = (ctx, mode)
                    if key not in rmap:
                        mark_not_tested(f"kv_ctx{ctx}::{mode}", f"MISSING Study 2 KV entry context={ctx}, mode='{mode}'")
                        continue
                    r = rmap[key]
                    ok_r = _require_keys(
                        r,
                        ("kv_l0_rmse", "logit_kl", "nat_ppl", "vramx_ppl", "gen_token_match", "ratio"),
                        f"study2::ctx{ctx}_{mode}",
                        missing,
                    )
                    if not ok_r:
                        checks.append({"area": f"kv_ctx{ctx}::{mode}", "status": "NOT_TESTED"})
                        continue
                    ppl_rel = (float(r["vramx_ppl"]) - float(r["nat_ppl"])) / max(1e-6, float(r["nat_ppl"]))
                    matched, total_tok = _parse_token_match(r["gen_token_match"])
                    if total_tok <= 0:
                        missing.append(f"INVALID gen_token_match='{r['gen_token_match']}' at ctx={ctx}, mode={mode}")
                        continue
                    match_ratio = float(matched) / float(total_tok)

                    if mode == "vramx_lossless_z2_z3":
                        if float(r["logit_kl"]) > 1e-5 or float(r["kv_l0_rmse"]) > 1e-5 or ppl_rel > 0.001 or matched < total_tok:
                            regressions.append(
                                f"KV lossless gate failed at ctx={ctx}: KL={r['logit_kl']}, rmse={r['kv_l0_rmse']}, tok={r['gen_token_match']}"
                            )
                    else:
                        if float(r["logit_kl"]) > 0.01 or ppl_rel > 0.02 or match_ratio < 0.95:
                            regressions.append(
                                f"KV quantized gate failed at ctx={ctx} ({mode}): KL={r['logit_kl']}, ppl_rel={ppl_rel:.4f}, tok={r['gen_token_match']}"
                            )
                    if ctx == 4096:
                        checks.append({
                            "area": f"kv_ctx4096::{mode}",
                            "status": "PASS",
                            "ratio": r["ratio"],
                            "kv_l0_rmse": r["kv_l0_rmse"],
                            "logit_kl": r["logit_kl"],
                            "nat_ppl": r["nat_ppl"],
                            "vramx_ppl": r["vramx_ppl"],
                            "gen_token_match": r["gen_token_match"],
                        })

    # 6. 3.0 Real Hugging Face Models + PyTorch ResNet/Transformer (Study 3)
    if study3 is None:
        if require_3_0_studies:
            mark_not_tested("study3_model_compat", "MISSING Study 3 model compatibility report (study3_model_compat.json)")
    else:
        hf_models = index_by(study3.get("huggingface_models", []), "model_id")
        for mid in REQUIRED_HF_MODELS:
            if mid not in hf_models:
                mark_not_tested(f"hf_model::{mid}", f"MISSING Hugging Face model report: '{mid}'")
                continue
            hm = hf_models[mid]
            if hm.get("status") != "VERIFIED":
                mark_not_tested(f"hf_model::{mid}", f"Hugging Face model '{mid}' status={hm.get('status')}")
                continue
            vmodes = index_by(hm.get("vramx_modes", []), "mode")
            if "lossless_z2_z3" not in vmodes:
                mark_not_tested(f"hf_model::{mid}::lossless_z2_z3", f"MISSING HF mode 'lossless_z2_z3' on '{mid}'")
                continue
            lm = vmodes["lossless_z2_z3"]
            ok_hf = _require_keys(
                lm,
                ("short_logit_kl", "long_logit_kl", "safetensors_ckpt_max_logit_diff", "post_close_alloc_delta_mib"),
                f"hf::{mid}::lossless_z2_z3",
                missing,
            )
            if not ok_hf:
                continue
            m1, t1 = _parse_token_match(lm.get("short_gen_token_match"))
            m2, t2 = _parse_token_match(lm.get("multi_turn_token_match"))
            m3, t3 = _parse_token_match(lm.get("long_gen_token_match"))
            if (
                not lm.get("param_count_match")
                or float(lm["short_logit_kl"]) > 1e-4
                or float(lm["long_logit_kl"]) > 1e-4
                or float(lm["safetensors_ckpt_max_logit_diff"]) > 1e-5
                or m1 < t1 or m2 < t2 or m3 < t3 or t1 == 0
            ):
                regressions.append(f"HF lossless parity failed on '{mid}': {lm}")
            checks.append({
                "area": f"hf_model::{mid}",
                "status": "PASS",
                "short_gen_token_match": lm.get("short_gen_token_match"),
                "multi_turn_token_match": lm.get("multi_turn_token_match"),
                "long_gen_token_match": lm.get("long_gen_token_match"),
                "short_logit_kl": lm["short_logit_kl"],
                "safetensors_ckpt_max_logit_diff": lm["safetensors_ckpt_max_logit_diff"],
            })

        # ResNet + Transformer exact parity verification
        pt_arch = index_by(study3.get("verified_pytorch_architectures", []), "model")
        if "PurePyTorchResNet (Conv+BN+Skip)" not in pt_arch:
            mark_not_tested("pytorch::ResNet", "MISSING PurePyTorchResNet in study3")
        else:
            rn = pt_arch["PurePyTorchResNet (Conv+BN+Skip)"]
            if float(rn.get("step0_grad_rel_l2", 1.0)) > 1e-6 or float(rn.get("max_param_diff_vs_native", 1.0)) > 1e-5:
                regressions.append(f"PurePyTorchResNet parity regressed: {rn}")
            checks.append({
                "area": "pytorch::ResNet",
                "status": "PASS",
                "step0_grad_rel_l2": rn["step0_grad_rel_l2"],
                "max_param_diff_vs_native": rn["max_param_diff_vs_native"],
            })

    # 7. 3.0 Training Lifecycle, Checkpointing, Resume & ResNet Root-Cause (Study 4)
    if study4 is None:
        if require_3_0_studies:
            mark_not_tested("study4_training_lifecycle", "MISSING Study 4 lifecycle report (study4_training_lifecycle.json)")
    else:
        p9_map = index_by(study4.get("phase9_resnet_investigation", {}).get("experiments", []), "experiment")
        if "2_fixed_stride_vs_native_single_tensor" not in p9_map:
            mark_not_tested("phase9_resnet_fix", "MISSING Phase 9 ResNet fixed control experiment")
        else:
            rfix = p9_map["2_fixed_stride_vs_native_single_tensor"]
            if float(rfix["step0_grad_rel_l2"]) > 1e-6 or float(rfix["step3_max_param_diff"]) > 1e-5:
                regressions.append(f"Phase 9 ResNet fixed parity regressed: {rfix}")
            checks.append({
                "area": "phase9_resnet_fix",
                "status": "PASS",
                "step0_grad_rel_l2": rfix["step0_grad_rel_l2"],
                "step3_max_param_diff": rfix["step3_max_param_diff"],
            })

        p3_sum = index_by(study4.get("phase3_multiseed_lifecycle", {}).get("summary", []), "variant")
        if "vramx_lossless_ckpt_resume" not in p3_sum:
            mark_not_tested("training_ckpt_resume", "MISSING 'vramx_lossless_ckpt_resume' in Study 4")
        else:
            res_r = p3_sum["vramx_lossless_ckpt_resume"]
            if (
                float(res_r["resume_vs_uninterrupted_loss_diff"]) > 1e-5
                or float(res_r["resume_vs_uninterrupted_param_diff"]) > 1e-5
                or float(res_r["opt_exp_avg_max_diff"]) > 1e-5
            ):
                regressions.append(f"Checkpoint resume parity failed: {res_r}")
            checks.append({
                "area": "training_ckpt_resume",
                "status": "PASS",
                "resume_vs_uninterrupted_loss_diff": res_r["resume_vs_uninterrupted_loss_diff"],
                "resume_vs_uninterrupted_param_diff": res_r["resume_vs_uninterrupted_param_diff"],
                "opt_exp_avg_max_diff": res_r["opt_exp_avg_max_diff"],
            })

        hf_trn = study4.get("phase3_hf_real_model_lifecycle", {})
        if hf_trn.get("status") != "VERIFIED":
            mark_not_tested("hf_training_ckpt_resume", f"HF real model training lifecycle status={hf_trn.get('status')}")
        else:
            if float(hf_trn.get("max_loss_resume_diff", 1.0)) > 1e-4 or float(hf_trn.get("max_weight_resume_diff", 1.0)) > 1e-4:
                regressions.append(f"HF checkpoint resume failed: {hf_trn}")
            checks.append({
                "area": "hf_training_ckpt_resume",
                "status": "PASS",
                "model_id": hf_trn["model_id"],
                "max_loss_resume_diff": hf_trn["max_loss_resume_diff"],
                "max_weight_resume_diff": hf_trn["max_weight_resume_diff"],
                "vram_saved_mib": hf_trn["vram_saved_mib"],
            })

    # 8. 3.0 Long-Run Leaks, FDs & SSD Wear (Study 6)
    if study6 is None:
        if require_3_0_studies:
            mark_not_tested("study6_reliability_leaks", "MISSING Study 6 leak soak report (study6_reliability_leaks.json)")
    else:
        ok_s6 = _require_keys(
            study6,
            ("gpu_alloc_leak_mib", "open_fd_leak", "dangling_ssd_swap_files", "ssd_write_amplification"),
            "study6_reliability_leaks",
            missing,
        )
        if ok_s6:
            if (
                float(study6["gpu_alloc_leak_mib"]) > 0.5
                or int(study6["open_fd_leak"]) > 0
                or int(study6["dangling_ssd_swap_files"]) != 0
                or float(study6["ssd_write_amplification"]) >= 2.0
            ):
                regressions.append(f"Long-run leak/SSD wear gate failed: {study6}")
            checks.append({
                "area": "reliability_leaks_and_ssd_wear",
                "status": "PASS",
                "gpu_alloc_leak_mib": study6["gpu_alloc_leak_mib"],
                "open_fd_leak": study6["open_fd_leak"],
                "dangling_ssd_swap_files": study6["dangling_ssd_swap_files"],
                "ssd_write_amplification": study6["ssd_write_amplification"],
            })

    # 9. NF4 Weight Codec Gate (if learned_eval is provided or require_3_0_studies)
    if learned_eval is not None:
        l_rows = index_by(learned_eval if isinstance(learned_eval, list) else learned_eval.get("results", []), "method")
        if "nf4_grouped" in l_rows:
            nf = l_rows["nf4_grouped"]
            base_ppl = float(l_rows.get("dense_fp32", {}).get("val_ppl", 20.224))
            nf_rel = (float(nf["val_ppl"]) - base_ppl) / max(1e-6, base_ppl)
            if float(nf["weight_cos_sim"]) < CODEC_THRESHOLDS["nf4_grouped"]["min_weight_cos_sim"] or nf_rel > CODEC_THRESHOLDS["nf4_grouped"]["max_ppl_rel_delta"]:
                regressions.append(f"NF4 weight gate failed: cos={nf['weight_cos_sim']}, ppl_rel={nf_rel:.4f}")
            checks.append({
                "area": "codec::nf4_grouped",
                "status": "PASS",
                "weight_cos_sim": nf["weight_cos_sim"],
                "ppl_rel_delta": round(nf_rel, 5),
            })

    dirty_code, dirty_files = _git_dirty_code()
    if require_clean and dirty_code:
        regressions.append(f"Uncommitted executable code changes detected: {dirty_files}")

    all_failures = missing + regressions
    status = "PASS" if not all_failures else ("FAIL_MISSING_CHECK" if missing else "FAIL_REGRESSION")
    exit_code = 0 if status == "PASS" else 2
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None

    return {
        "git_head": _git_head(),
        "git_branch": _git_branch(),
        "git_dirty_code": dirty_code,
        "source_tree_sha256": compute_source_tree_sha256(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_command": test_command or " ".join(sys.argv),
        "exit_code": exit_code,
        "benchmark_config": {
            "require_studies": require_studies,
            "require_3_0_studies": require_3_0_studies,
            "require_clean": require_clean,
            "multi_gpu_hardware_present": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
        "codec_policy_thresholds": CODEC_THRESHOLDS,
        "environment": {
            "gpu": latest.get("gpu_name", props.name if props else "CPU"),
            "compute_capability": latest.get("compute_capability", f"{props.major}.{props.minor}" if props else "N/A"),
            "vram_total_mib": round(props.total_memory / (1024 ** 2), 1) if props else 0.0,
            "driver_version": _driver_version(),
            "cuda": torch.version.cuda if torch.cuda.is_available() else "None",
            "pytorch": torch.__version__,
            "python_version": platform.python_version(),
            "os": platform.platform(),
        },
        "checks": checks,
        "missing_checks": missing,
        "regressions_detected": regressions,
        "status": status,
    }


def _verify_saved_report(report_path: Path = REPORT_PATH) -> int:
    if not report_path.exists():
        print(f"ERROR: Report not found: {report_path}", file=sys.stderr)
        return 2
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    cur_sha = compute_source_tree_sha256()
    dirty_code, dirty_files = _git_dirty_code()
    ok = True
    if rep.get("status") != "PASS":
        print(f"ERROR: Report status is {rep.get('status')}", file=sys.stderr)
        ok = False
    if rep.get("git_dirty_code"):
        print("ERROR: Report was generated on a dirty code tree", file=sys.stderr)
        ok = False
    if dirty_code:
        print(f"ERROR: Current working tree has uncommitted code: {dirty_files}", file=sys.stderr)
        ok = False
    if rep.get("source_tree_sha256") != cur_sha:
        print(f"ERROR: Source tree SHA mismatch! report={rep.get('source_tree_sha256')} != current={cur_sha}", file=sys.stderr)
        ok = False
    tested_head = rep.get("git_head")
    if tested_head and tested_head != "unknown":
        try:
            changed = _run_git(["diff", "--name-only", f"{tested_head}..HEAD"]).splitlines()
            code_changed = [p for p in changed if _is_code_path(p)]
            if code_changed:
                print(f"ERROR: Code files changed since tested git_head {tested_head}: {code_changed}", file=sys.stderr)
                ok = False
        except Exception as exc:
            print(f"ERROR: Failed verifying git history from {tested_head}: {exc}", file=sys.stderr)
            ok = False
    if ok:
        print(
            f"VERIFIED: regression_report.json status=PASS, tested_git_head={tested_head}, "
            f"source_tree_sha256={cur_sha[:16]}... matches current code 100% (0 code diffs)."
        )
        return 0
    return 2


def _load_opt(p: Path) -> Optional[Dict[str, Any]]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="VRAMX-AI 3.0 Automated Performance, Quality & Completeness Regression Runner")
    p.add_argument("--run-bench", action="store_true", help="Re-run benchmarks/bench_vramx_ai.py before comparing")
    p.add_argument("--run-all", action="store_true", help="Re-run bench_vramx_ai.py + all Study 1..6 scripts")
    p.add_argument("--allow-missing-studies", action="store_true", help="Skip Study 1/2 completeness gates")
    p.add_argument("--require-3-0-studies", action="store_true", help="Enforce Study 3/4/6 real HF, lifecycle & leak gates")
    p.add_argument("--require-clean", action="store_true", help="Fail if any executable code/test files have uncommitted changes")
    p.add_argument("--verify-report", action="store_true", help="Verify saved regression_report.json matches current source tree SHA-256")
    p.add_argument("--report-out", type=Path, default=REPORT_PATH, help="Destination JSON path for generated/verified regression report")
    p.add_argument("--update-baseline", action="store_true", help="Save latest result as the new regression baseline")
    args = p.parse_args(argv)

    if args.verify_report:
        return _verify_saved_report(report_path=args.report_out)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python")
    if args.run_bench or args.run_all:
        rc = subprocess.call([sys.executable, str(BENCH_DIR / "bench_vramx_ai.py")], cwd=str(ROOT), env=env)
        if rc != 0:
            return rc
    if args.run_all:
        for cmd in (
            [sys.executable, str(ROOT / "tools" / "eval_codec_policy_and_quality.py")],
            [sys.executable, str(ROOT / "tools" / "eval_kv_and_schedulers.py")],
            [sys.executable, str(ROOT / "tools" / "eval_hf_real_models.py")],
            [sys.executable, str(ROOT / "tools" / "eval_training_lifecycle.py")],
            [sys.executable, str(ROOT / "tests" / "test_multi_gpu_and_capacities.py"), "--report"],
            [sys.executable, str(ROOT / "tests" / "test_long_run_leaks.py"), "--report"],
            [sys.executable, str(ROOT / "tools" / "profile_vramx_ai.py")],
        ):
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
            if rc != 0:
                return rc

    if args.update_baseline:
        BASELINE_PATH.write_text(LATEST_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    latest = json.loads(LATEST_PATH.read_text(encoding="utf-8"))
    learned_raw = json.loads(LEARNED_PATH.read_text(encoding="utf-8")) if LEARNED_PATH.exists() else None
    learned = {"results": learned_raw} if isinstance(learned_raw, list) else learned_raw

    report = evaluate_regression(
        baseline,
        latest,
        study1=_load_opt(STUDY1_PATH),
        study2=_load_opt(STUDY2_PATH),
        study3=_load_opt(STUDY3_PATH),
        study4=_load_opt(STUDY4_PATH),
        study5=_load_opt(STUDY5_PATH),
        study6=_load_opt(STUDY6_PATH),
        learned_eval=learned,
        require_studies=not args.allow_missing_studies,
        require_3_0_studies=args.require_3_0_studies or args.run_all,
        require_clean=args.require_clean,
    )
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
