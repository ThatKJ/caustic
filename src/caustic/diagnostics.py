"""Reusable scientific diagnostics extending CAUSTIC Days 2-5.

Pure NumPy implementations for:
- Multi-bin calibration audits (equal-width ECE, AdaECE, CW-ECE, Brier, NLL)
- Temperature-scaling shift sensitivity (T < 1 vs T > 1 NLL deltas)
- Split conformal alpha sweeps (LAC, APS u=0, randomized APS, Mondrian LAC)
- Exact Mann-Whitney U within- vs. cross-group Simpson's paradox decomposition
- Wilson score intervals & Holm-Bonferroni step-down multiplicity correction
- Class-stratified abstention fairness & exact paired transition accounting
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from caustic.calibration import fit_temperature_scaling
from caustic.conformal import fit_split_conformal, predict_conformal_sets
from caustic.metrics import (
    binary_auroc,
    brier_score,
    classwise_ece,
    expected_calibration_error,
    nll_score,
    softmax,
)


def multi_bin_calibration_audit(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    bin_counts: Sequence[int] = (5, 10, 15, 20, 30),
) -> dict[str, Any]:
    """Audit calibration across multiple bin counts alongside proper scoring rules."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2 or len(p) != len(y) or len(y) == 0:
        raise ValueError("probs (N, K) and y_true (N,) must be non-empty and aligned")

    per_bins: dict[str, Any] = {}
    for nb in bin_counts:
        ew = expected_calibration_error(p, y, n_bins=int(nb), adaptive=False)
        ad = expected_calibration_error(p, y, n_bins=int(nb), adaptive=True)
        cw = classwise_ece(p, y, n_bins=int(nb))
        per_bins[str(int(nb))] = {
            "ece": ew["ece"],
            "mce": ew["mce"],
            "ada_ece": ad["ece"],
            "cw_ece": cw["mean_cw_ece"],
            "per_class_cw_ece": cw["per_class_cw_ece"],
        }
    return {
        "n": int(len(y)),
        "accuracy": float(np.mean(np.argmax(p, axis=1) == y)),
        "mean_confidence": float(np.mean(np.max(p, axis=1))),
        "nll": nll_score(p, y),
        "brier": brier_score(p, y),
        "by_n_bins": per_bins,
    }


def temperature_shift_sensitivity(
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    eval_sets: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Fit T on ``cal_logits`` and report before/after NLL, Brier, ECE across ``eval_sets``."""
    t_opt = fit_temperature_scaling(cal_logits, cal_labels)
    out: dict[str, Any] = {
        "temperature": float(t_opt),
        "regime": "sharpening_T<1" if t_opt < 1.0 else ("softening_T>1" if t_opt > 1.0 else "identity"),
        "conditions": {},
    }
    for name, (logits, labels) in eval_sets.items():
        p_raw = softmax(logits, temperature=1.0)
        p_cal = softmax(logits, temperature=t_opt)
        nll_raw, nll_cal = nll_score(p_raw, labels), nll_score(p_cal, labels)
        ece_raw = expected_calibration_error(p_raw, labels, n_bins=10)["ece"]
        ece_cal = expected_calibration_error(p_cal, labels, n_bins=10)["ece"]
        out["conditions"][name] = {
            "nll_raw": nll_raw,
            "nll_temp": nll_cal,
            "delta_nll": nll_cal - nll_raw,
            "brier_raw": brier_score(p_raw, labels),
            "brier_temp": brier_score(p_cal, labels),
            "ece_raw": ece_raw,
            "ece_temp": ece_cal,
            "delta_ece": ece_cal - ece_raw,
            "accuracy_unchanged": bool(
                np.array_equal(np.argmax(p_raw, axis=1), np.argmax(p_cal, axis=1))
            ),
        }
    return out


def conformal_alpha_sweep(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    eval_sets: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    alphas: Sequence[float] = (0.05, 0.10, 0.20),
    randomize_seed: int = 0,
) -> dict[str, Any]:
    """Compare LAC, APS (u=0), randomized APS, and Mondrian LAC across alpha values.

    For randomized APS, calibration uses ``randomize_seed`` and each evaluation split
    receives a distinct deterministic seed (``randomize_seed + 1 + split_index``) so
    calibration and evaluation uniforms ``u`` are strictly independent even when split
    sizes match (e.g., ``n_cal == n_id_test == 1200``). Every coverage estimate also
    carries an exact Wilson 95% score interval.
    """
    methods = [
        ("lac", "lac", False),
        ("aps_u0", "aps", False),
        ("aps_rand", "aps", True),
        ("mondrian_lac", "mondrian_lac", False),
    ]
    k = int(cal_probs.shape[1])
    eval_names = list(eval_sets.keys())
    eval_seeds = {cname: int(randomize_seed) + 1 + idx for idx, cname in enumerate(eval_names)}
    out: dict[str, Any] = {
        "randomize_seed_cal": int(randomize_seed),
        "randomize_seeds_eval": eval_seeds,
        "alphas": {},
    }
    for alpha in alphas:
        akey = f"{alpha:.2f}"
        out["alphas"][akey] = {}
        for label, method, randomize in methods:
            cal = fit_split_conformal(
                cal_probs,
                cal_labels,
                alpha=float(alpha),
                method=method,
                randomize=randomize,
                seed=int(randomize_seed),
            )
            cond_res: dict[str, Any] = {}
            for cname in eval_names:
                probs, y = eval_sets[cname]
                y_arr = np.asarray(y, dtype=np.int64)
                n_all = int(len(y_arr))
                cset = predict_conformal_sets(cal, probs, seed=eval_seeds[cname])
                covered = cset[np.arange(n_all), y_arr]
                sizes = np.sum(cset, axis=1)
                n_cov = int(np.sum(covered))
                per_class: dict[str, float | None] = {}
                per_class_ci: dict[str, list[float] | None] = {}
                for c in range(k):
                    mask = y_arr == c
                    nc = int(np.sum(mask))
                    if nc:
                        kc = int(np.sum(covered[mask]))
                        per_class[str(c)] = float(kc / nc)
                        lo, hi = wilson_ci(kc, nc)
                        per_class_ci[str(c)] = [lo, hi]
                    else:
                        per_class[str(c)] = None
                        per_class_ci[str(c)] = None
                vals = [v for v in per_class.values() if v is not None]
                mlo, mhi = wilson_ci(n_cov, n_all)
                cond_res[cname] = {
                    "n": n_all,
                    "marginal_coverage": float(n_cov / n_all),
                    "marginal_wilson_ci95": [mlo, mhi],
                    "worst_class_coverage": float(min(vals)) if vals else None,
                    "per_class_coverage": per_class,
                    "per_class_wilson_ci95": per_class_ci,
                    "mean_set_size": float(np.mean(sizes)),
                    "empty_rate": float(np.mean(sizes == 0)),
                    "singleton_rate": float(np.mean(sizes == 1)),
                    "full_set_rate": float(np.mean(sizes == k)),
                    "eval_seed": eval_seeds[cname] if randomize else None,
                }
            out["alphas"][akey][label] = {"calibrator": cal, "conditions": cond_res}
    return out


def wilson_ci(k: int, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval (safe at boundary counts k=0 and k=n)."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid counts k={k}, n={n}")
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value out of [0, 1]: {p}")
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def mann_whitney_decomposition(
    y_binary: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Exact within-group vs. cross-group Mann-Whitney U pair decomposition of AUROC.

    Verifies algebraically:
        pooled_auroc == w_within * within_auroc + w_cross * cross_auroc
    where weights are exact fractions of total (positive, negative) ordered pairs.
    """
    y = np.asarray(y_binary, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if not (len(y) == len(s) == len(g)) or len(y) == 0:
        raise ValueError("y_binary, scores, and groups must be non-empty and aligned")

    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    total_pairs = len(pos) * len(neg)
    if total_pairs == 0:
        return {
            "pooled_auroc": None,
            "total_pairs": 0,
            "within_pairs": 0,
            "cross_pairs": 0,
            "identity_error": 0.0,
        }

    s_pos = s[pos][:, None]
    s_neg = s[neg][None, :]
    win = (s_pos > s_neg).astype(np.float64) + 0.5 * (s_pos == s_neg).astype(np.float64)
    same_group = g[pos][:, None] == g[neg][None, :]

    within_pairs = int(np.sum(same_group))
    cross_pairs = total_pairs - within_pairs
    within_u = float(np.sum(win[same_group])) if within_pairs else 0.0
    cross_u = float(np.sum(win[~same_group])) if cross_pairs else 0.0
    pooled_u = within_u + cross_u

    pooled_auc = pooled_u / total_pairs
    within_auc = (within_u / within_pairs) if within_pairs else None
    cross_auc = (cross_u / cross_pairs) if cross_pairs else None
    w_within = within_pairs / total_pairs
    w_cross = cross_pairs / total_pairs

    recon = (w_within * (within_auc or 0.0)) + (w_cross * (cross_auc or 0.0))
    err = abs(pooled_auc - recon)
    ref_auc = binary_auroc(y, s)
    assert ref_auc is not None and abs(pooled_auc - ref_auc) < 1e-12
    assert err < 1e-12

    return {
        "pooled_auroc": float(pooled_auc),
        "total_pairs": int(total_pairs),
        "within_pairs": int(within_pairs),
        "cross_pairs": int(cross_pairs),
        "w_within": float(w_within),
        "w_cross": float(w_cross),
        "within_auroc": float(within_auc) if within_auc is not None else None,
        "cross_auroc": float(cross_auc) if cross_auc is not None else None,
        "identity_error": float(err),
    }


def class_stratified_abstention(
    probs: np.ndarray,
    y_true: np.ndarray,
    uncertainty: np.ndarray,
    *,
    threshold: float,
    class_names: Sequence[str] = ("no_sub", "cdm", "axion"),
) -> dict[str, Any]:
    """Compare abstention rate and selective accuracy across classes at a fixed threshold."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    u = np.asarray(uncertainty, dtype=np.float64)
    accept = u <= float(threshold)
    correct = np.argmax(p, axis=1) == y

    per_class: dict[str, Any] = {}
    for ci, cname in enumerate(class_names):
        m = y == ci
        nc = int(np.sum(m))
        n_acc = int(np.sum(m & accept))
        sel_acc = float(np.mean(correct[m & accept])) if n_acc else None
        per_class[cname] = {
            "n": nc,
            "rejection_rate": float(1.0 - n_acc / nc) if nc else None,
            "coverage": float(n_acc / nc) if nc else None,
            "selective_accuracy": sel_acc,
            "raw_accuracy": float(np.mean(correct[m])) if nc else None,
        }
    n_acc_all = int(np.sum(accept))
    return {
        "threshold": float(threshold),
        "overall_coverage": float(n_acc_all / len(y)),
        "overall_rejection_rate": float(1.0 - n_acc_all / len(y)),
        "overall_selective_accuracy": float(np.mean(correct[accept])) if n_acc_all else None,
        "per_class": per_class,
    }


def paired_transition_summary(
    nom_probs: np.ndarray,
    shift_probs: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, Any]:
    """Exact paired correctness transitions with accounting identity check."""
    y = np.asarray(y_true, dtype=np.int64)
    c_nom = np.argmax(nom_probs, axis=1) == y
    c_sh = np.argmax(shift_probs, axis=1) == y
    p_nom = np.argmax(nom_probs, axis=1)
    p_sh = np.argmax(shift_probs, axis=1)

    c_to_i = int(np.sum(c_nom & ~c_sh))
    i_to_c = int(np.sum(~c_nom & c_sh))
    flips = int(np.sum(p_nom != p_sh))
    n = len(y)
    acc_nom = float(np.mean(c_nom))
    acc_sh = float(np.mean(c_sh))
    accounting_err = abs((i_to_c - c_to_i) / n - (acc_sh - acc_nom))
    assert accounting_err < 1e-12
    denom = c_to_i + i_to_c
    return {
        "n": int(n),
        "acc_nominal": acc_nom,
        "acc_shifted": acc_sh,
        "delta_acc": acc_sh - acc_nom,
        "c_to_i": c_to_i,
        "i_to_c": i_to_c,
        "flip_rate": float(flips / n),
        "asymmetry_index": float((c_to_i - i_to_c) / denom) if denom else 0.0,
        "accounting_error": float(accounting_err),
    }
