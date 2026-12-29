"""Day 1 benchmark: logit margin vs MSP, predictive entropy, and probability margin.

Evaluates strictly read-only from saved ``results/logits/model1_logits.npz``.
Does NOT modify existing baseline outputs in ``results/metrics/caustic_results.json``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from caustic.calibration import logit_margin_uncertainty, uncertainty_scores_single
from caustic.metrics import binary_auroc, risk_coverage_curve, softmax
from caustic.stats import holm_bonferroni_adjust, paired_group_bootstrap

ROOT = Path(__file__).resolve().parents[1]
LOGITS_PATH = ROOT / "results" / "logits" / "model1_logits.npz"
RESULTS_PATH = ROOT / "results" / "metrics" / "caustic_results.json"
OUT_JSON = ROOT / "results" / "metrics" / "day1_logit_margin_benchmark.json"
OUT_CSV = ROOT / "results" / "metrics" / "day1_logit_margin_table.csv"


def _eval_methods(
    probs: np.ndarray,
    logits: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    corr = (pred == y_true).astype(np.float64)
    err = (pred != y_true).astype(np.int64)
    unc_map = uncertainty_scores_single(probs, logits=logits)
    lm = unc_map["logit_margin_uncertainty"]

    out: dict[str, Any] = {"accuracy": float(np.mean(corr)), "n_errors": int(np.sum(err)), "methods": {}, "diffs_lm_minus": {}}
    for name, vec in unc_map.items():
        rc = risk_coverage_curve(corr, vec, matched_coverages=(0.5, 0.7, 0.8, 1.0))
        auc_bs = paired_group_bootstrap(
            groups,
            lambda idx, e=err, s=vec: float("nan") if binary_auroc(e[idx], s[idx]) is None else float(binary_auroc(e[idx], s[idx])),
            n_boot=n_boot,
            seed=seed,
            null_value=0.50,
        )
        out["methods"][name] = {
            "failure_auroc": auc_bs["point"],
            "auroc_ci95_low": auc_bs["ci95_low"],
            "auroc_ci95_high": auc_bs["ci95_high"],
            "aurc": rc["aurc"],
            "e_aurc": rc["e_aurc"],
            "risk_at_80cov": rc["risk_at_coverage"]["0.80"],
        }
        if name != "logit_margin_uncertainty":
            diff_bs = paired_group_bootstrap(
                groups,
                lambda idx, e=err, s1=lm, s2=vec: (
                    float("nan")
                    if (binary_auroc(e[idx], s1[idx]) is None or binary_auroc(e[idx], s2[idx]) is None)
                    else float(binary_auroc(e[idx], s1[idx]) - binary_auroc(e[idx], s2[idx]))
                ),
                n_boot=n_boot,
                seed=seed,
                null_value=0.0,
            )
            out["diffs_lm_minus"][name] = diff_bs
    return out


def main() -> None:
    d = np.load(LOGITS_PATH, allow_pickle=False)
    res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    seeds = res["seeds"]
    temps = res["temperatures_fitted_on_temp_cal"]
    conds = res["conditions"]
    y_b = d["bench_labels"]
    g_b = d["bench_groups"]

    # 1. Pre-specified comparison on ensemble raw-logit average (mean z) AND memTS-logit average (mean z/T)
    logit_avg_raw: dict[str, Any] = {}
    logit_avg_ts: dict[str, Any] = {}
    # 2. Single-model temperature-scaling invariance check (per seed + radial)
    single_model_summary: dict[str, Any] = {}
    # 3. Scale-mismatch stress test: pooling raw vs TS logit margins from seed2 (T=0.607) & seed3 (T=1.479)
    scale_stress: dict[str, Any] = {}

    for cond in conds:
        z_raw_ens = np.mean([d[f"logits__cnn_seed{s}__{cond}"] for s in seeds], axis=0)
        p_raw_ens = softmax(z_raw_ens, 1.0)
        logit_avg_raw[cond] = _eval_methods(p_raw_ens, z_raw_ens, y_b, g_b)

        z_ts_ens = np.mean([d[f"logits__cnn_seed{s}__{cond}"] / temps[f"cnn_seed{s}"] for s in seeds], axis=0)
        p_ts_ens = softmax(z_ts_ens, 1.0)
        logit_avg_ts[cond] = _eval_methods(p_ts_ens, z_ts_ens, y_b, g_b)

    # Multiplicity adjustment (Holm-Bonferroni across m=11 conditions) for LM - MSP & LM - prob_margin & LM - entropy
    holm_raw: dict[str, dict[str, float]] = {}
    holm_ts: dict[str, dict[str, float]] = {}
    for cmp in ("msp_uncertainty", "margin_uncertainty", "entropy"):
        holm_raw[cmp] = holm_bonferroni_adjust(
            {c: logit_avg_raw[c]["diffs_lm_minus"][cmp]["p_raw_two_sided"] for c in conds}
        )
        holm_ts[cmp] = holm_bonferroni_adjust(
            {c: logit_avg_ts[c]["diffs_lm_minus"][cmp]["p_raw_two_sided"] for c in conds}
        )

    # Per-seed & radial comparison + exact T-scaling invariance verification
    max_invariance_diff = 0.0
    for model_name in [f"cnn_seed{s}" for s in seeds] + ["radial"]:
        t_val = float(temps[model_name])
        per_cond = {}
        for cond in ("nominal", "psf_016", "bkg_002", "mass_095", "ring_matched"):
            z = d[f"logits__{model_name}__{cond}"]
            p_raw = softmax(z, 1.0)
            p_ts = softmax(z, t_val)
            err = (np.argmax(p_raw, axis=1) != y_b).astype(np.int64)
            u_lm_raw = logit_margin_uncertainty(z)
            u_lm_ts = logit_margin_uncertainty(z / t_val)
            auc_lm_raw = binary_auroc(err, u_lm_raw)
            auc_lm_ts = binary_auroc(err, u_lm_ts)
            diff_inv = abs((auc_lm_raw or 0.0) - (auc_lm_ts or 0.0))
            max_invariance_diff = max(max_invariance_diff, diff_inv)
            per_cond[cond] = {
                "lm_raw_auroc": auc_lm_raw,
                "lm_ts_auroc": auc_lm_ts,
                "msp_raw_auroc": binary_auroc(err, 1.0 - np.max(p_raw, axis=1)),
                "msp_ts_auroc": binary_auroc(err, 1.0 - np.max(p_ts, axis=1)),
                "prob_margin_raw_auroc": binary_auroc(err, uncertainty_scores_single(p_raw)["margin_uncertainty"]),
                "entropy_raw_auroc": binary_auroc(err, uncertainty_scores_single(p_raw)["entropy"]),
                "mean_raw_logit_margin": float(np.mean(-u_lm_raw)),
                "mean_ts_logit_margin": float(np.mean(-u_lm_ts)),
            }
        single_model_summary[model_name] = {"temperature": t_val, "conditions": per_cond}

    # Cross-model scale mismatch stress test: pool seed2 (T=0.607) + seed3 (T=1.479) + radial (T=0.184) predictions
    for cond in ("nominal", "psf_016", "bkg_002"):
        models_pool = ["cnn_seed2", "cnn_seed3", "radial"]
        errs = np.concatenate([
            (np.argmax(d[f"logits__{m}__{cond}"], axis=1) != y_b).astype(np.int64) for m in models_pool
        ])
        raw_lm_pool = np.concatenate([logit_margin_uncertainty(d[f"logits__{m}__{cond}"]) for m in models_pool])
        ts_lm_pool = np.concatenate([logit_margin_uncertainty(d[f"logits__{m}__{cond}"] / temps[m]) for m in models_pool])
        ts_msp_pool = np.concatenate([
            1.0 - np.max(softmax(d[f"logits__{m}__{cond}"], temps[m]), axis=1) for m in models_pool
        ])
        scale_stress[cond] = {
            "pooled_models": models_pool,
            "raw_logit_margin_auroc": binary_auroc(errs, raw_lm_pool),
            "ts_logit_margin_auroc": binary_auroc(errs, ts_lm_pool),
            "ts_msp_auroc": binary_auroc(errs, ts_msp_pool),
            "mean_raw_margins_by_model": {
                m: float(np.mean(-logit_margin_uncertainty(d[f"logits__{m}__{cond}"]))) for m in models_pool
            },
            "mean_ts_margins_by_model": {
                m: float(np.mean(-logit_margin_uncertainty(d[f"logits__{m}__{cond}"] / temps[m]))) for m in models_pool
            },
        }

    # Also test exact binary-class edge note: for K=2, LM == MSP == prob_margin == entropy monotonically!
    # Check K=3 correlation between LM and MSP on nominal vs psf_016
    report = {
        "experiment": "day1_logit_margin_benchmark_v1",
        "hypothesis": (
            "On K=3 strong-lensing classifiers, raw logit margin -(z_(1)-z_(2)) avoids softmax "
            "saturation and may differ in failure-detection AUROC from MSP, entropy, and probability "
            "margin; however, because raw logits are scale-dependent, pooling unscaled margins across "
            "differently scaled models (e.g., CNN seeds and radial ridge) is expected to degrade ranking."
        ),
        "single_model_T_invariance_max_abs_diff": max_invariance_diff,
        "ensemble_raw_logit_avg": logit_avg_raw,
        "ensemble_memts_logit_avg": logit_avg_ts,
        "holm_bonferroni_raw_logit_avg": holm_raw,
        "holm_bonferroni_memts_logit_avg": holm_ts,
        "single_model_summary": single_model_summary,
        "cross_model_scale_stress_test": scale_stress,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        cols = [
            "condition", "lm_auroc", "lm_ci95", "msp_auroc", "pm_auroc", "ent_auroc",
            "lm_minus_msp", "lm_minus_msp_ci95", "p_holm_lm_msp",
            "lm_minus_ent", "p_holm_lm_ent", "lm_aurc", "msp_aurc", "ent_aurc",
        ]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in conds:
            r = logit_avg_raw[c]
            ms = r["methods"]
            d_msp = r["diffs_lm_minus"]["msp_uncertainty"]
            d_ent = r["diffs_lm_minus"]["entropy"]
            w.writerow({
                "condition": c,
                "lm_auroc": f"{ms['logit_margin_uncertainty']['failure_auroc']:.4f}",
                "lm_ci95": f"[{ms['logit_margin_uncertainty']['auroc_ci95_low']:.3f},{ms['logit_margin_uncertainty']['auroc_ci95_high']:.3f}]",
                "msp_auroc": f"{ms['msp_uncertainty']['failure_auroc']:.4f}",
                "pm_auroc": f"{ms['margin_uncertainty']['failure_auroc']:.4f}",
                "ent_auroc": f"{ms['entropy']['failure_auroc']:.4f}",
                "lm_minus_msp": f"{d_msp['point']:+.4f}",
                "lm_minus_msp_ci95": f"[{d_msp['ci95_low']:+.3f},{d_msp['ci95_high']:+.3f}]",
                "p_holm_lm_msp": f"{holm_raw['msp_uncertainty'][c]:.4f}",
                "lm_minus_ent": f"{d_ent['point']:+.4f}",
                "p_holm_lm_ent": f"{holm_raw['entropy'][c]:.4f}",
                "lm_aurc": f"{ms['logit_margin_uncertainty']['aurc']:.4f}",
                "msp_aurc": f"{ms['msp_uncertainty']['aurc']:.4f}",
                "ent_aurc": f"{ms['entropy']['aurc']:.4f}",
            })
    print(f"Wrote {OUT_JSON} and {OUT_CSV}")
    print(f"Single-model T-scaling invariance max |ΔAUROC| = {max_invariance_diff:.2e}")
    print("\n=== ENSEMBLE RAW LOGIT AVG (mean z): LM vs MSP / ProbMargin / Entropy ===")
    for c in conds:
        r = logit_avg_raw[c]
        m = r["methods"]
        dm = r["diffs_lm_minus"]["msp_uncertainty"]
        de = r["diffs_lm_minus"]["entropy"]
        print(f"  {c:13s}: LM={m['logit_margin_uncertainty']['failure_auroc']:.3f} MSP={m['msp_uncertainty']['failure_auroc']:.3f} "
              f"PM={m['margin_uncertainty']['failure_auroc']:.3f} H={m['entropy']['failure_auroc']:.3f} | "
              f"LM-MSP={dm['point']:+.3f} [{dm['ci95_low']:+.3f},{dm['ci95_high']:+.3f}] pH={holm_raw['msp_uncertainty'][c]:.4f} | "
              f"LM-H={de['point']:+.3f} pH={holm_raw['entropy'][c]:.4f}")
    print("\n=== CROSS-MODEL SCALE MISMATCH STRESS TEST (seed2 T=0.61 + seed3 T=1.48 + radial T=0.18) ===")
    for c, sc in scale_stress.items():
        print(f"  {c:10s}: raw_LM={sc['raw_logit_margin_auroc']:.3f}  TS_LM={sc['ts_logit_margin_auroc']:.3f}  TS_MSP={sc['ts_msp_auroc']:.3f} | "
              f"raw_margins={ {k: round(v,2) for k,v in sc['mean_raw_margins_by_model'].items()} }")


if __name__ == "__main__":
    main()
