"""Calibration methods (pure NumPy) and ensemble uncertainty decompositions."""

from __future__ import annotations

import math

import numpy as np

from caustic.metrics import EPS, nll_score, predictive_entropy, softmax


def fit_temperature_scaling(
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
    n_grid: int = 80,
    n_refine: int = 40,
) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on an independent calibration split.

    Uses log-space coarse grid search followed by golden-section refinement
    so it requires zero SciPy dependency and guarantees deterministic convergence.
    """
    logits = np.asarray(cal_logits, dtype=np.float64)
    labels = np.asarray(cal_labels, dtype=np.int64)
    if logits.ndim != 2 or len(logits) != len(labels) or len(labels) == 0:
        raise ValueError("cal_logits (N, K) and cal_labels (N,) must be non-empty and aligned")

    def loss(log_t: float) -> float:
        return nll_score(softmax(logits, temperature=math.exp(log_t)), labels)

    lo_log, hi_log = math.log(t_min), math.log(t_max)
    grid = np.linspace(lo_log, hi_log, n_grid)
    vals = [loss(float(g)) for g in grid]
    best_i = int(np.argmin(vals))
    a = float(grid[max(0, best_i - 1)])
    b = float(grid[min(n_grid - 1, best_i + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(n_refine):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)

    return float(math.exp(0.5 * (a + b)))


def logit_margin_uncertainty(logits: np.ndarray) -> np.ndarray:
    """Negative raw logit margin ``-(z_(1) - z_(2))`` (higher = more uncertain).

    Warning: raw logit margins are scale-dependent. Multiplying a single model's
    logits by ``1/T`` (T > 0) preserves its within-model ranking (AUROC/AURC)
    identically, but changes absolute margin values — so raw margins must NOT be
    pooled or compared directly across models with different logit scales.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2:
        raise ValueError(f"Expected logits of shape (N, K) with K >= 2, got {z.shape}")
    sorted_z = np.sort(z, axis=1)
    margin = sorted_z[:, -1] - sorted_z[:, -2]
    return -margin


def uncertainty_scores_single(
    probs: np.ndarray,
    logits: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute single-model inference-time uncertainty signals (higher = more uncertain)."""
    p = np.asarray(probs, dtype=np.float64)
    msp_unc = 1.0 - np.max(p, axis=1)
    # Margin uncertainty: 1 - (p_top1 - p_top2)
    sorted_p = np.sort(p, axis=1)
    margin_unc = 1.0 - (sorted_p[:, -1] - sorted_p[:, -2])
    ent = predictive_entropy(p, normalized=True)
    out = {
        "msp_uncertainty": msp_unc,
        "margin_uncertainty": margin_unc,
        "entropy": ent,
    }
    if logits is not None:
        out["logit_margin_uncertainty"] = logit_margin_uncertainty(logits)
    return out


def ensemble_uncertainty_decomposition(seed_probs: np.ndarray) -> dict[str, np.ndarray]:
    """Decompose predictive uncertainty across M ensemble members.

    Parameters
    ----------
    seed_probs:
        Array of shape ``(M, N, K)`` containing calibrated or uncalibrated probabilities
        for ``M`` models evaluated on the same ``N`` ordered samples.

    Returns
    -------
    Dictionary with:
      - ``mean_probs``: ``(N, K)`` average predictive distribution
      - ``total_entropy``: ``H[E_m(p_m)]`` (total predictive uncertainty, normalized)
      - ``expected_entropy``: ``E_m[H(p_m)]`` (aleatoric proxy, normalized)
      - ``mutual_information``: ``H[E_m(p_m)] - E_m[H(p_m)]`` (epistemic / JSD)
      - ``msp_uncertainty``: ``1 - max_k mean_probs_k``
      - ``margin_uncertainty``: ``1 - (top1 - top2)``
      - ``vote_disagreement``: fraction of members disagreeing with ensemble argmax
    """
    arr = np.asarray(seed_probs, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected seed_probs of shape (M, N, K), got {arr.shape}")
    m, _, k = arr.shape
    log_k = math.log(k)
    mean_p = np.mean(arr, axis=0)
    total_h = predictive_entropy(mean_p, normalized=True)
    member_h = predictive_entropy(arr, normalized=True)
    expected_h = np.mean(member_h, axis=0)
    mi = np.maximum(0.0, total_h - expected_h)

    ens_pred = np.argmax(mean_p, axis=1)
    member_preds = np.argmax(arr, axis=2)
    vote_disagree = np.mean(member_preds != ens_pred[None, :], axis=0)

    # Pairwise variance across member probability vectors (summed over classes)
    prob_var = np.sum(np.var(arr, axis=0, ddof=0), axis=1)

    sorted_mean = np.sort(mean_p, axis=1)
    return {
        "mean_probs": mean_p,
        "total_entropy": total_h,
        "expected_entropy": expected_h,
        "mutual_information": mi,
        "msp_uncertainty": 1.0 - np.max(mean_p, axis=1),
        "margin_uncertainty": 1.0 - (sorted_mean[:, -1] - sorted_mean[:, -2]),
        "vote_disagreement": vote_disagree,
        "probability_variance": prob_var,
        "num_members": np.array(m, dtype=np.int64),
        "log_k": np.array(log_k, dtype=np.float64),
    }


def probs_to_centered_logits(probs: np.ndarray) -> np.ndarray:
    """Fallback conversion when only probabilities exist: log(p) centered per row."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    lp = np.log(p)
    return lp - np.mean(lp, axis=1, keepdims=True)
