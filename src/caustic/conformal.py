"""From-scratch Split Conformal Prediction for multiclass classification.

Implements:
1. LAC (Least Ambiguous Set-Valued Classifier; Sadinle et al. 2019): s(x, y) = 1 - p_y(x)
2. APS (Adaptive Prediction Sets; Romano et al. 2020): cumulative sorted probabilities
3. Class-conditional (Mondrian) LAC conformal prediction

Note: Finite-sample coverage P(Y in C(X)) >= 1 - alpha holds strictly under
exchangeability between calibration and evaluation points. Under arbitrary
distribution shifts, this guarantee does NOT hold unconditionally.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact conformal finite-sample quantile: ceil((n + 1)(1 - alpha)) / n."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        raise ValueError("Calibration score array must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(s[max(0, rank - 1)])


def lac_nonconformity_scores(probs: np.ndarray, y_true: np.ndarray | None = None) -> np.ndarray:
    """LAC score matrix (N, K) or true-label scores (N,): s(x, y) = 1 - p_y(x)."""
    p = np.asarray(probs, dtype=np.float64)
    if y_true is None:
        return 1.0 - p
    y = np.asarray(y_true, dtype=np.int64)
    return 1.0 - p[np.arange(len(y)), y]


def aps_nonconformity_scores(
    probs: np.ndarray,
    y_true: np.ndarray | None = None,
    *,
    randomize: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """APS cumulative probability score matrix (N, K) or true-label vector (N,).

    Uses the standard Romano, Sesia & Candes (2020) generalized inverse CDF score
    ``E(x, y; u) = sum_{ranked before y} p + u * p_y``. When ``randomize=False``
    we use the deterministic non-empty boundary convention ``u = 0`` (strictly
    prior cumulative mass ``cumsum_p - sorted_p``) identically at calibration
    and prediction time, guaranteeing ``E(x, top1) = 0 <= qhat`` and therefore
    zero empty prediction sets while preserving exact finite-sample validity
    under exchangeability.
    """
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    order = np.argsort(-p, axis=1, kind="mergesort")
    sorted_p = np.take_along_axis(p, order, axis=1)
    cumsum_p = np.cumsum(sorted_p, axis=1)

    if randomize:
        rng = np.random.default_rng(seed)
        u = rng.uniform(0.0, 1.0, size=(n, 1))
        adj = cumsum_p - u * sorted_p
    else:
        # u = 0 limit: cumulative mass strictly before label y in descending order
        adj = cumsum_p - sorted_p

    scores = np.empty_like(p)
    rows = np.arange(n)[:, None]
    scores[rows, order] = adj

    if y_true is None:
        return scores
    y = np.asarray(y_true, dtype=np.int64)
    return scores[np.arange(n), y]


def fit_split_conformal(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    *,
    alpha: float = 0.10,
    method: str = "lac",
    randomize: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Calibrate split conformal threshold(s) strictly on an independent calibration split."""
    p = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(cal_labels, dtype=np.int64)
    if p.ndim != 2 or len(p) != len(y) or len(y) == 0:
        raise ValueError("cal_probs (N, K) and cal_labels (N,) must be non-empty and aligned")
    num_classes = p.shape[1]

    if method == "lac":
        s_cal = lac_nonconformity_scores(p, y)
        qhat = _finite_sample_quantile(s_cal, alpha)
        return {
            "method": "lac",
            "alpha": float(alpha),
            "n_cal": int(len(y)),
            "qhat": float(qhat),
            "randomize": False,
        }
    if method == "aps":
        s_cal = aps_nonconformity_scores(p, y, randomize=randomize, seed=seed)
        qhat = _finite_sample_quantile(s_cal, alpha)
        return {
            "method": "aps",
            "alpha": float(alpha),
            "n_cal": int(len(y)),
            "qhat": float(qhat),
            "randomize": bool(randomize),
        }
    if method == "mondrian_lac":
        s_cal = lac_nonconformity_scores(p, y)
        qhats = []
        counts = []
        for c in range(num_classes):
            mask = y == c
            counts.append(int(np.sum(mask)))
            qhats.append(_finite_sample_quantile(s_cal[mask], alpha))
        return {
            "method": "mondrian_lac",
            "alpha": float(alpha),
            "n_cal": int(len(y)),
            "n_cal_per_class": counts,
            "qhats": qhats,
            "randomize": False,
        }
    raise ValueError(f"Unknown conformal method: {method!r}")


def predict_conformal_sets(
    calibrator: dict[str, Any],
    probs: np.ndarray,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Return boolean prediction-set membership matrix ``(N, K)``."""
    p = np.asarray(probs, dtype=np.float64)
    method = calibrator["method"]
    if method == "lac":
        scores = lac_nonconformity_scores(p)
        return scores <= float(calibrator["qhat"])
    if method == "aps":
        scores = aps_nonconformity_scores(
            p, randomize=bool(calibrator.get("randomize", False)), seed=seed
        )
        return scores <= float(calibrator["qhat"])
    if method == "mondrian_lac":
        scores = lac_nonconformity_scores(p)
        qhats = np.asarray(calibrator["qhats"], dtype=np.float64)[None, :]
        return scores <= qhats
    raise ValueError(f"Unknown conformal method: {method!r}")


def evaluate_conformal_sets(
    pred_sets: np.ndarray,
    y_true: np.ndarray,
    *,
    target_coverage: float,
) -> dict[str, Any]:
    """Evaluate empirical marginal, class-conditional coverage, set sizes, and efficiency."""
    sets = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(y_true, dtype=np.int64)
    n, k = sets.shape
    covered = sets[np.arange(n), y]
    sizes = np.sum(sets, axis=1)

    per_class_cov = []
    per_class_size = []
    for c in range(k):
        mask = y == c
        if int(np.sum(mask)) > 0:
            per_class_cov.append(float(np.mean(covered[mask])))
            per_class_size.append(float(np.mean(sizes[mask])))
        else:
            per_class_cov.append(None)
            per_class_size.append(None)

    emp_cov = float(np.mean(covered))
    singleton_mask = sizes == 1
    singleton_acc = (
        float(np.mean(covered[singleton_mask])) if int(np.sum(singleton_mask)) > 0 else None
    )
    return {
        "n": int(n),
        "target_coverage": float(target_coverage),
        "empirical_coverage": emp_cov,
        "coverage_gap": float(emp_cov - target_coverage),
        "avg_set_size": float(np.mean(sizes)),
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(singleton_mask)),
        "singleton_accuracy": singleton_acc,
        "full_set_rate": float(np.mean(sizes == k)),
        "per_class_coverage": per_class_cov,
        "per_class_avg_set_size": per_class_size,
        "worst_class_coverage": min(v for v in per_class_cov if v is not None),
        "size_histogram": {str(s): int(np.sum(sizes == s)) for s in range(k + 1)},
    }
