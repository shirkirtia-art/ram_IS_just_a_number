#!/usr/bin/env python3
"""VRAMX-AI 2.0 Section 9: Strict Automated Performance, Quality & Completeness Regression Runner.

Enforces:
- Hard failures on missing benchmark configurations, contexts, modes, or metric keys (no silent skips).
- Performance & VRAM bounds comparing baseline vs latest benchmarks.
- Complete numerical quality gates across training (`grad_rel_l2_step0`, `max_loss_curve_diff`,
  `logit_kl_vs_native`, `val_ppl_mean`, `max_param_diff`) and long-context KV inference
  (`kv_rmse`, `logit_kl`, `vramx_ppl` vs `nat_ppl`, `gen_token_match`, `out_cos_sim`).
- Cryptographic source-tree provenance (`git_head`, `git_dirty_code`, `source_tree_sha256`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
BASELINE_PATH = BENCH_DIR / "vramx_ai_2_0_baseline.json"
LATEST_PATH = BENCH_DIR / "vramx_ai_results.json"
STUDY1_PATH = BENCH_DIR / "study1_policy_quality.json"
STUDY2_PATH = BENCH_DIR / "study2_kv_scheduler.json"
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


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _git_dirty_code() -> Tuple[bool, List[str]]:
    """Return True if any executable code/test/build file differs from HEAD."""
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", "status", "--porcelain"],
            cwd=str(ROOT),
            text=True,
        )
    except Exception:
        return False, []
    dirty_paths: List[str] = []
    code_suffixes = (".py", ".cu", ".cuh", ".h", ".cpp", ".hpp")
    for line in out.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip().split(" -> ")[-1]
        if path == "Makefile" or path == "bin/vramx" or path.endswith(code_suffixes):
            dirty_paths.append(path)
    return len(dirty_paths) > 0, dirty_paths


def compute_source_tree_sha256(root: Path = ROOT) -> str:
    """Deterministic SHA-256 over all source/test/benchmark code (invariant across doc/JSON-only commits)."""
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
    require_studies: bool = True,
    require_clean: bool = False,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    regressions: List[str] = []
    missing: List[str] = []

    def index_by(lst: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
        return {str(r[key]): r for r in lst if key in r}

    # 1. Required Training Checks
    if "training_comparison" not in baseline or "training_comparison" not in latest:
        missing.append("MISSING section 'training_comparison' in baseline or latest")
    else:
        base_trn = index_by(baseline["training_comparison"], "config")
        lat_trn = index_by(latest["training_comparison"], "config")
        for cfg in REQUIRED_TRAINING_CONFIGS:
            if cfg not in base_trn:
                missing.append(f"MISSING baseline training config: '{cfg}'")
                continue
            if cfg not in lat_trn:
                missing.append(f"MISSING latest training config: '{cfg}'")
                continue
            b, l = base_trn[cfg], lat_trn[cfg]
            ok_k = _require_keys(b, ("step_ms", "peak_vram_mib"), f"baseline.training::{cfg}", missing)
            ok_k &= _require_keys(
                l, ("step_ms", "peak_vram_mib", "loss_diff", "max_param_diff"), f"latest.training::{cfg}", missing
            )
            if not ok_k:
                continue

            step_delta = _pct_delta(float(b["step_ms"]), float(l["step_ms"]))
            vram_delta = _pct_delta(float(b["peak_vram_mib"]), float(l["peak_vram_mib"]))
            if cfg != "A. Native PyTorch":
                if step_delta > 10.0:
                    regressions.append(f"Training {cfg} step_ms regressed +{step_delta:.1f}%")
                if vram_delta > 10.0:
                    regressions.append(f"Training {cfg} peak_vram_mib regressed +{vram_delta:.1f}%")
            if cfg in ("C. libvramx + Adaptive Lossless", "E. Complete VRAMX-AI"):
                if float(l["max_param_diff"]) > 1e-4 or float(l["loss_diff"]) > 1e-5:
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
                "baseline_step_ms": b["step_ms"],
                "latest_step_ms": l["step_ms"],
                "step_ms_delta_pct": round(step_delta, 2),
                "baseline_vram_mib": b["peak_vram_mib"],
                "latest_vram_mib": l["peak_vram_mib"],
                "vram_delta_pct": round(vram_delta, 2),
                "loss_diff": l["loss_diff"],
                "max_param_diff": l["max_param_diff"],
            })

    # 2. Required Inference Checks
    if "inference_comparison" not in baseline or "inference_comparison" not in latest:
        missing.append("MISSING section 'inference_comparison' in baseline or latest")
    else:
        base_inf = index_by(baseline["inference_comparison"], "config")
        lat_inf = index_by(latest["inference_comparison"], "config")
        for cfg in REQUIRED_INFERENCE_CONFIGS:
            if cfg not in base_inf:
                missing.append(f"MISSING baseline inference config: '{cfg}'")
                continue
            if cfg not in lat_inf:
                missing.append(f"MISSING latest inference config: '{cfg}'")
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
                continue

            tok_delta = _pct_delta(float(b["decode_tok_s"]), float(l["decode_tok_s"]))
            ft_delta = _pct_delta(float(b["first_token_ms"]), float(l["first_token_ms"]))
            if cfg != "A. Native PyTorch":
                if tok_delta < -10.0:
                    regressions.append(f"Inference {cfg} tok/s regressed {tok_delta:.1f}%")
                if float(l["out_cos_sim"]) < 0.995 or float(l["kv_cos_sim"]) < 0.995:
                    regressions.append(
                        f"Inference {cfg} numerical similarity dropped (out_cos={l['out_cos_sim']}, kv_cos={l['kv_cos_sim']})"
                    )
                if cfg == "C. libvramx + Adaptive Lossless" and float(l["kv_rmse"]) > 1e-5:
                    regressions.append(f"Inference {cfg} lossless KV RMSE non-zero ({l['kv_rmse']})")
                if cfg in ("D. libvramx + AI Quantization", "E. Complete VRAMX-AI") and float(l["kv_comp_ratio"]) < 2.5:
                    regressions.append(f"Inference {cfg} KV ratio dropped to {l['kv_comp_ratio']}x")
            checks.append({
                "area": f"inference::{cfg}",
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

    # 3. Required 12k Long-Context KV Scaling (explicit separation of vs Native vs Baseline VRAMX-AI)
    blc = baseline.get("long_context_kv_scaling")
    llc = latest.get("long_context_kv_scaling")
    if not isinstance(blc, dict) or not isinstance(llc, dict):
        missing.append("MISSING section 'long_context_kv_scaling' in baseline or latest")
    else:
        ok_k = _require_keys(blc, ("vramx_ai_peak_vram_mib", "elapsed_ms"), "baseline.kv_12k_scaling", missing)
        ok_k &= _require_keys(
            llc,
            (
                "logical_kv_mib",
                "native_peak_vram_mib",
                "vramx_ai_peak_vram_mib",
                "elapsed_ms",
                "vram_reduction_ratio",
                "zone1_gpu_mib",
                "zone2_gpu_mib",
            ),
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

    # 4. Multi-Seed Numerical Quality Gates (Study 1: grad diff, loss curve, PPL, KL divergence)
    if study1 is None:
        if require_studies:
            missing.append("MISSING Study 1 numerical quality report (study1_policy_quality.json)")
    else:
        s4 = study1.get("section4_numerical_quality", {})
        mat = s4.get("training_quality_matrix")
        if not isinstance(mat, list):
            missing.append("MISSING 'section4_numerical_quality.training_quality_matrix' in Study 1")
        else:
            vmap = index_by(mat, "variant")
            if "native_fp32_ref" not in vmap:
                missing.append("MISSING Study 1 variant 'native_fp32_ref'")
            else:
                ref_ppl = float(vmap["native_fp32_ref"].get("val_ppl_mean", 0.0))
                for vname in REQUIRED_STUDY1_VARIANTS:
                    if vname not in vmap:
                        missing.append(f"MISSING Study 1 variant '{vname}'")
                        continue
                    r = vmap[vname]
                    ok_v = _require_keys(
                        r,
                        ("grad_rel_l2_step0", "grad_cos_step0", "val_ppl_mean", "val_acc_mean_pct", "logit_kl_vs_native"),
                        f"study1::{vname}",
                        missing,
                    )
                    if not ok_v:
                        continue
                    if vname == "native_fp32_ref":
                        continue
                    ppl_rel = (float(r["val_ppl_mean"]) - ref_ppl) / max(1e-6, ref_ppl)
                    if vname == "vramx_lossless":
                        max_lc = r.get("max_loss_curve_diff")
                        if not _is_finite_num(max_lc):
                            missing.append("MISSING metric 'max_loss_curve_diff' in study1::vramx_lossless")
                        elif float(max_lc) > 1e-4:
                            regressions.append(f"Study 1 lossless max_loss_curve_diff={max_lc} > 1e-4")
                        if float(r["grad_rel_l2_step0"]) > 1e-6 or float(r["logit_kl_vs_native"]) > 1e-5 or ppl_rel > 0.001:
                            regressions.append(
                                f"Study 1 lossless gate failed (grad_l2={r['grad_rel_l2_step0']}, KL={r['logit_kl_vs_native']}, ppl_rel={ppl_rel:.4f})"
                            )
                    else:
                        if float(r["logit_kl_vs_native"]) > 0.05 or ppl_rel > 0.03 or float(r["grad_cos_step0"]) < 0.999:
                            regressions.append(
                                f"Study 1 {vname} quality gate failed (KL={r['logit_kl_vs_native']}, ppl_rel={ppl_rel:.4f}, grad_cos={r['grad_cos_step0']})"
                            )
                    checks.append({
                        "area": f"quality_study1::{vname}",
                        "grad_rel_l2_step0": r["grad_rel_l2_step0"],
                        "grad_cos_step0": r["grad_cos_step0"],
                        "val_ppl_mean": r["val_ppl_mean"],
                        "ppl_rel_delta": round(ppl_rel, 5),
                        "logit_kl_vs_native": r["logit_kl_vs_native"],
                        "val_acc_mean_pct": r["val_acc_mean_pct"],
                    })

    # 5. Long-Context KV Quality & Token-Parity Gates (Study 2: 256..4096 contexts)
    if study2 is None:
        if require_studies:
            missing.append("MISSING Study 2 KV scaling report (study2_kv_scheduler.json)")
    else:
        rows = study2.get("section5_kv_validation", {}).get("context_scaling_rows")
        if not isinstance(rows, list):
            missing.append("MISSING 'section5_kv_validation.context_scaling_rows' in Study 2")
        else:
            rmap = {(int(r["context"]), str(r["mode"])): r for r in rows if "context" in r and "mode" in r}
            for ctx in REQUIRED_KV_CONTEXTS:
                for mode in REQUIRED_KV_MODES:
                    key = (ctx, mode)
                    if key not in rmap:
                        missing.append(f"MISSING Study 2 KV entry context={ctx}, mode='{mode}'")
                        continue
                    r = rmap[key]
                    ok_r = _require_keys(
                        r,
                        ("kv_l0_rmse", "logit_kl", "nat_ppl", "vramx_ppl", "gen_token_match", "ratio"),
                        f"study2::ctx{ctx}_{mode}",
                        missing,
                    )
                    if not ok_r:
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
                            "ratio": r["ratio"],
                            "kv_l0_rmse": r["kv_l0_rmse"],
                            "logit_kl": r["logit_kl"],
                            "nat_ppl": r["nat_ppl"],
                            "vramx_ppl": r["vramx_ppl"],
                            "gen_token_match": r["gen_token_match"],
                        })

    dirty_code, dirty_files = _git_dirty_code()
    if require_clean and dirty_code:
        regressions.append(f"Uncommitted executable code changes detected: {dirty_files}")

    all_failures = missing + regressions
    status = "PASS" if not all_failures else ("FAIL_MISSING_CHECK" if missing else "FAIL_REGRESSION")
    return {
        "git_head": _git_head(),
        "git_dirty_code": dirty_code,
        "source_tree_sha256": compute_source_tree_sha256(),
        "environment": {
            "gpu": latest.get("gpu_name", "CPU"),
            "compute_capability": latest.get("compute_capability", "N/A"),
            "cuda": torch.version.cuda if torch.cuda.is_available() else "None",
            "pytorch": torch.__version__,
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
        print(
            f"ERROR: Source tree SHA mismatch! report={rep.get('source_tree_sha256')} != current={cur_sha}",
            file=sys.stderr,
        )
        ok = False
    if ok:
        print(
            f"VERIFIED: regression_report.json status=PASS, git_head={rep.get('git_head')}, "
            f"source_tree_sha256={cur_sha[:16]}... matches current code 100%."
        )
        return 0
    return 2


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="VRAMX-AI Automated Performance, Quality & Completeness Regression Runner")
    p.add_argument("--run-bench", action="store_true", help="Re-run benchmarks/bench_vramx_ai.py before comparing")
    p.add_argument("--run-all", action="store_true", help="Re-run bench_vramx_ai.py + Study 1 (quality) + Study 2 (KV scaling)")
    p.add_argument("--allow-missing-studies", action="store_true", help="Only validate core benchmark JSON without requiring Study 1/2 JSONs")
    p.add_argument("--require-clean", action="store_true", help="Fail if any code/test files have uncommitted git modifications")
    p.add_argument("--verify-report", action="store_true", help="Verify existing regression_report.json matches current source tree SHA-256")
    p.add_argument("--update-baseline", action="store_true", help="Save latest result as the new regression baseline")
    args = p.parse_args(argv)

    if args.verify_report:
        return _verify_saved_report()

    env = dict(**__import__("os").environ, PYTHONPATH=str(ROOT / "python"))
    if args.run_bench or args.run_all:
        rc = subprocess.call([sys.executable, str(BENCH_DIR / "bench_vramx_ai.py")], cwd=str(ROOT), env=env)
        if rc != 0:
            return rc
    if args.run_all:
        for script in ("eval_codec_policy_and_quality.py", "eval_kv_and_schedulers.py"):
            rc = subprocess.call([sys.executable, str(ROOT / "tools" / script)], cwd=str(ROOT), env=env)
            if rc != 0:
                return rc

    if args.update_baseline:
        BASELINE_PATH.write_text(LATEST_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    latest = json.loads(LATEST_PATH.read_text(encoding="utf-8"))
    study1 = json.loads(STUDY1_PATH.read_text(encoding="utf-8")) if STUDY1_PATH.exists() else None
    study2 = json.loads(STUDY2_PATH.read_text(encoding="utf-8")) if STUDY2_PATH.exists() else None

    report = evaluate_regression(
        baseline,
        latest,
        study1=study1,
        study2=study2,
        require_studies=not args.allow_missing_studies,
        require_clean=args.require_clean,
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
