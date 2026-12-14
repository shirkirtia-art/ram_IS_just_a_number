#!/usr/bin/env python3
"""VRAMX-AI 2.0 Section 9: Automated Performance & Quality Regression Runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
BASELINE_PATH = BENCH_DIR / "vramx_ai_2_0_baseline.json"
LATEST_PATH = BENCH_DIR / "vramx_ai_results.json"
REPORT_PATH = BENCH_DIR / "regression_report.json"


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _pct_delta(base: float, cur: float) -> float:
    if abs(base) < 1e-9:
        return 0.0
    return ((cur - base) / abs(base)) * 100.0


def evaluate_regression(baseline: Dict[str, Any], latest: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    regressions: List[str] = []

    def index_by(lst: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
        return {str(r[key]): r for r in lst}

    # 1. AI Training comparison ("E. Complete VRAMX-AI")
    base_trn = index_by(baseline.get("training_comparison", []), "config")
    lat_trn = index_by(latest.get("training_comparison", []), "config")
    for cfg in ("C. libvramx + Adaptive Lossless", "E. Complete VRAMX-AI"):
        if cfg in base_trn and cfg in lat_trn:
            b, l = base_trn[cfg], lat_trn[cfg]
            step_delta = _pct_delta(b["step_ms"], l["step_ms"])
            vram_delta = _pct_delta(b["peak_vram_mib"], l["peak_vram_mib"])
            reg_step = step_delta > 10.0  # >10% slower than baseline is a regression
            reg_vram = vram_delta > 10.0
            reg_qual = l["max_param_diff"] > 1e-4 or str(l["max_param_diff"]) == "nan"
            if reg_step:
                regressions.append(f"Training {cfg} step_ms regressed +{step_delta:.1f}%")
            if reg_vram:
                regressions.append(f"Training {cfg} peak_vram_mib regressed +{vram_delta:.1f}%")
            if reg_qual:
                regressions.append(f"Training {cfg} numerical parity violated (max_param_diff={l['max_param_diff']})")
            checks.append({
                "area": f"training::{cfg}",
                "baseline_step_ms": b["step_ms"],
                "latest_step_ms": l["step_ms"],
                "step_ms_delta_pct": round(step_delta, 2),
                "baseline_vram_mib": b["peak_vram_mib"],
                "latest_vram_mib": l["peak_vram_mib"],
                "vram_delta_pct": round(vram_delta, 2),
                "max_param_diff": l["max_param_diff"],
            })

    # 2. LLM Inference comparison
    base_inf = index_by(baseline.get("inference_comparison", []), "config")
    lat_inf = index_by(latest.get("inference_comparison", []), "config")
    for cfg in ("C. libvramx + Adaptive Lossless", "D. libvramx + AI Quantization", "E. Complete VRAMX-AI"):
        if cfg in base_inf and cfg in lat_inf:
            b, l = base_inf[cfg], lat_inf[cfg]
            tok_delta = _pct_delta(b["decode_tok_s"], l["decode_tok_s"])
            ft_delta = _pct_delta(b["first_token_ms"], l["first_token_ms"])
            if tok_delta < -10.0:
                regressions.append(f"Inference {cfg} tok/s regressed {tok_delta:.1f}%")
            if l.get("out_cos_sim", 1.0) < 0.995:
                regressions.append(f"Inference {cfg} out_cos_sim dropped to {l.get('out_cos_sim')}")
            checks.append({
                "area": f"inference::{cfg}",
                "baseline_tok_s": b["decode_tok_s"],
                "latest_tok_s": l["decode_tok_s"],
                "tok_s_delta_pct": round(tok_delta, 2),
                "baseline_first_token_ms": b["first_token_ms"],
                "latest_first_token_ms": l["first_token_ms"],
                "first_token_delta_pct": round(ft_delta, 2),
                "kv_comp_ratio": l["kv_comp_ratio"],
                "out_cos_sim": l.get("out_cos_sim", 1.0),
            })

    # 3. 12k Long-Context KV scaling
    blc = baseline.get("long_context_kv_scaling", {})
    llc = latest.get("long_context_kv_scaling", {})
    if blc and llc and "vramx_ai_peak_vram_mib" in blc:
        v_delta = _pct_delta(blc["vramx_ai_peak_vram_mib"], llc["vramx_ai_peak_vram_mib"])
        t_delta = _pct_delta(blc["elapsed_ms"], llc["elapsed_ms"])
        if v_delta > 10.0:
            regressions.append(f"12k KV scaling peak VRAM regressed +{v_delta:.1f}%")
        if t_delta > 15.0:
            regressions.append(f"12k KV scaling time regressed +{t_delta:.1f}%")
        checks.append({
            "area": "kv_12k_scaling",
            "baseline_vram_mib": blc["vramx_ai_peak_vram_mib"],
            "latest_vram_mib": llc["vramx_ai_peak_vram_mib"],
            "vram_delta_pct": round(v_delta, 2),
            "baseline_ms": blc["elapsed_ms"],
            "latest_ms": llc["elapsed_ms"],
            "elapsed_delta_pct": round(t_delta, 2),
            "vram_reduction_ratio": llc["vram_reduction_ratio"],
        })

    return {
        "git_head": _git_head(),
        "environment": {
            "gpu": latest.get("gpu_name", "CPU"),
            "compute_capability": latest.get("compute_capability", "N/A"),
            "cuda": torch.version.cuda if torch.cuda.is_available() else "None",
            "pytorch": torch.__version__,
        },
        "checks": checks,
        "regressions_detected": regressions,
        "status": "PASS" if not regressions else "FAIL_REGRESSION",
    }


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="VRAMX-AI Automated Performance & Quality Regression Runner")
    p.add_argument("--run-bench", action="store_true", help="Re-run benchmarks/bench_vramx_ai.py before comparing")
    p.add_argument("--update-baseline", action="store_true", help="Save latest result as the new regression baseline")
    args = p.parse_args(argv)

    if args.run_bench:
        rc = subprocess.call([sys.executable, str(BENCH_DIR / "bench_vramx_ai.py")], cwd=str(ROOT))
        if rc != 0:
            return rc

    if args.update_baseline:
        BASELINE_PATH.write_text(LATEST_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    latest = json.loads(LATEST_PATH.read_text(encoding="utf-8"))
    report = evaluate_regression(baseline, latest)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
