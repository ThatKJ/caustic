"""Pure-NumPy scientific reliability, calibration, selective prediction, and paired-transition metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

EPS = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with positive scalar temperature scaling."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def predictive_entropy(probs: np.ndarray, *, normalized: bool = False) -> np.ndarray:
    """Shannon entropy H(p) = -sum_k p_k log p_k (optionally normalized to [0, 1])."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    h = -np.sum(p * np.log(p), axis=-1)
    if normalized:
        h = h / np.log(p.shape[-1])
    return h


def nll_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Mean negative log-likelihood (cross-entropy loss)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    y = np.asarray(y_true, dtype=np.int64)
    if len(p) != len(y) or len(y) == 0:
        raise ValueError("probs and y_true must be non-empty and aligned")
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Multiclass Brier score: mean sum_k (p_k - 1[y=k])^2."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(p) != len(y) or len(y) == 0:
        raise ValueError("probs and y_true must be non-empty and aligned")
    one_hot = np.eye(p.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 10,
    adaptive: bool = False,
) -> dict[str, Any]:
    """Compute top-label ECE (equal-width or equal-mass adaptive bins) and reliability curve."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(p) != len(y) or len(y) == 0:
        raise ValueError("probs and y_true must be non-empty and aligned")
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)

    if adaptive:
        order = np.argsort(conf, kind="mergesort")
        splits = np.array_split(order, n_bins)
        bin_indices = [s for s in splits if len(s) > 0]
        edges = None
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_indices = []
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            if b == 0:
                mask = (conf >= lo) & (conf <= hi)
            else:
                mask = (conf > lo) & (conf <= hi)
            bin_indices.append(np.flatnonzero(mask))

    n = float(len(y))
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []
    for idx_pos, idx in enumerate(bin_indices):
        count = len(idx)
        lo_val = float(edges[idx_pos]) if edges is not None else (float(conf[idx].min()) if count else 0.0)
        hi_val = float(edges[idx_pos + 1]) if edges is not None else (float(conf[idx].max()) if count else 0.0)
        if count == 0:
            bins_out.append(
                {
                    "lower": lo_val,
                    "upper": hi_val,
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        mean_conf = float(np.mean(conf[idx]))
        acc = float(np.mean(correct[idx]))
        gap = abs(acc - mean_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins_out.append(
            {
                "lower": lo_val,
                "upper": hi_val,
                "count": int(count),
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "gap": float(gap),
            }
        )

    overconf = float(np.mean(conf) - np.mean(correct))
    return {
        "ece": float(ece),
        "mce": float(mce),
        "mean_confidence": float(np.mean(conf)),
        "accuracy": float(np.mean(correct)),
        "signed_confidence_gap": overconf,
        "adaptive": bool(adaptive),
        "n_bins": int(n_bins),
        "bins": bins_out,
    }


def classwise_ece(probs: np.ndarray, y_true: np.ndarray, *, n_bins: int = 10) -> dict[str, Any]:
    """One-vs-rest classwise ECE averaged across classes (Kull et al. 2019)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    k = p.shape[1]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    per_class: list[float] = []
    n = float(len(y))
    for c in range(k):
        pc = p[:, c]
        yc = (y == c).astype(np.float64)
        ec = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (pc >= lo) & (pc <= hi) if b == 0 else (pc > lo) & (pc <= hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                ec += (cnt / n) * abs(float(np.mean(yc[mask])) - float(np.mean(pc[mask])))
        per_class.append(float(ec))
    return {"mean_cw_ece": float(np.mean(per_class)), "per_class_cw_ece": per_class}


def binary_auroc(y_binary: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact Mann-Whitney U AUROC with average-rank tie handling (pure NumPy)."""
    y = np.asarray(y_binary, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def decompose_auroc_within_vs_cross(
    y_true: np.ndarray,
    y_err: np.ndarray,
    scores: np.ndarray,
    *,
    num_classes: int = 3,
) -> dict[str, Any]:
    """Exact algebraic decomposition of pooled AUROC into within-class vs cross-class pairs.

    Because every (error, correct) pair either shares the same true class
    (y_err == y_cor) or spans two different true classes (y_err != y_cor),
    the Mann-Whitney U statistic satisfies identically:
        AUROC_pooled = w_within * AUROC_within + w_cross * AUROC_cross
    where w_within = n_within_pairs / n_total_pairs and w_cross = 1 - w_within.
    """
    y = np.asarray(y_true, dtype=np.int64)
    err = np.asarray(y_err, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    err_idx = np.flatnonzero(err == 1)
    cor_idx = np.flatnonzero(err == 0)
    n_total = len(err_idx) * len(cor_idx)
    pooled = binary_auroc(err, s)
    if n_total == 0 or pooled is None:
        return {
            "pooled_auroc": pooled,
            "n_total_pairs": int(n_total),
            "within_pairs": 0,
            "cross_pairs": 0,
            "within_weight": None,
            "cross_weight": None,
            "within_auroc": None,
            "cross_auroc": None,
            "reconstructed_auroc": None,
            "reconstruction_error": None,
            "simpson_reversal": False,
            "per_class": [],
        }

    s_err = s[err_idx][:, None]
    s_cor = s[cor_idx][None, :]
    win = (s_err > s_cor).astype(np.float64) + 0.5 * (s_err == s_cor).astype(np.float64)
    same_cls = y[err_idx][:, None] == y[cor_idx][None, :]

    n_within = int(np.sum(same_cls))
    n_cross = int(n_total - n_within)
    within_auc = float(np.sum(win[same_cls]) / n_within) if n_within > 0 else None
    cross_auc = float(np.sum(win[~same_cls]) / n_cross) if n_cross > 0 else None
    w_within = float(n_within / n_total)
    w_cross = float(n_cross / n_total)
    recon = (w_within * within_auc if within_auc is not None else 0.0) + (
        w_cross * cross_auc if cross_auc is not None else 0.0
    )

    per_class = []
    for c in range(num_classes):
        mc = y == c
        ec = mc & (err == 1)
        cc = mc & (err == 0)
        n_ec, n_cc = int(np.sum(ec)), int(np.sum(cc))
        per_class.append(
            {
                "class_idx": c,
                "n_errors": n_ec,
                "n_correct": n_cc,
                "n_pairs": int(n_ec * n_cc),
                "mean_score_error": float(np.mean(s[ec])) if n_ec > 0 else None,
                "mean_score_correct": float(np.mean(s[cc])) if n_cc > 0 else None,
                "within_class_auroc": binary_auroc(err[mc], s[mc]) if (n_ec > 0 and n_cc > 0) else None,
            }
        )

    simpson_reversal = bool(
        within_auc is not None and cross_auc is not None and within_auc > 0.5 and pooled < 0.5
    )
    return {
        "pooled_auroc": float(pooled),
        "n_total_pairs": int(n_total),
        "within_pairs": n_within,
        "cross_pairs": n_cross,
        "within_weight": w_within,
        "cross_weight": w_cross,
        "within_auroc": within_auc,
        "cross_auroc": cross_auc,
        "reconstructed_auroc": float(recon),
        "reconstruction_error": float(abs(recon - pooled)),
        "simpson_reversal": simpson_reversal,
        "per_class": per_class,
    }


def macro_ovr_auroc(probs: np.ndarray, y_true: np.ndarray) -> float | None:
    """One-vs-rest macro AUROC across classes."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    aucs = []
    for c in range(p.shape[1]):
        val = binary_auroc((y == c).astype(np.int64), p[:, c])
        if val is not None:
            aucs.append(val)
    return float(np.mean(aucs)) if aucs else None


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> tuple[float, list[float]]:
    """Compute macro-F1 and per-class F1 scores."""
    y = np.asarray(y_true, dtype=np.int64)
    yh = np.asarray(y_pred, dtype=np.int64)
    per_class: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y == c) & (yh == c)))
        fp = int(np.sum((y != c) & (yh == c)))
        fn = int(np.sum((y == c) & (yh != c)))
        denom = 2 * tp + fp + fn
        per_class.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(per_class)), per_class


def risk_coverage_curve(
    correct: np.ndarray,
    uncertainty: np.ndarray,
    *,
    matched_coverages: tuple[float, ...] = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Compute exact selective risk-coverage curve, AURC, E-AURC, and failure-detection AUROC.

    Lower ``uncertainty`` means more certain (accepted first).
    Tie-breaking uses stable mergesort after sorting by uncertainty ascending.
    """
    corr = np.asarray(correct, dtype=np.float64)
    unc = np.asarray(uncertainty, dtype=np.float64)
    n = len(corr)
    if n == 0 or len(unc) != n:
        raise ValueError("correct and uncertainty must be non-empty and aligned")

    # Sort from most certain to least certain; to avoid tie-order bias, average
    # risks across tied uncertainty groups using cumulative expected risk.
    order = np.argsort(unc, kind="mergesort")
    sorted_u = unc[order]
    sorted_err = 1.0 - corr[order]

    # Exact average risk within tie blocks so constant uncertainty yields flat risk = base_risk.
    smooth_err = sorted_err.copy()
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_u[j] == sorted_u[i]:
            j += 1
        if j - i > 1:
            smooth_err[i:j] = float(np.mean(sorted_err[i:j]))
        i = j

    cum_err = np.cumsum(smooth_err)
    k = np.arange(1, n + 1, dtype=np.float64)
    coverages = k / float(n)
    risks = cum_err / k

    # AURC = mean risk over all n coverage steps (Geifman & El-Yaniv 2019).
    aurc = float(np.mean(risks))

    # Optimal oracle AURC: accepts all correct samples before any errors.
    total_err = float(np.sum(1.0 - corr))
    base_risk = total_err / float(n)
    n_corr = int(round(n - total_err))
    oracle_err = np.concatenate([np.zeros(n_corr), np.ones(n - n_corr)])
    oracle_risks = np.cumsum(oracle_err) / k
    oracle_aurc = float(np.mean(oracle_risks))
    e_aurc = aurc - oracle_aurc

    # Failure detection AUROC: higher uncertainty should predict error (y_err = 1).
    err_binary = (corr < 0.5).astype(np.int64)
    fail_auroc = binary_auroc(err_binary, unc)

    at_cov: dict[str, float] = {}
    for target in matched_coverages:
        idx = max(0, min(n - 1, int(np.ceil(target * n)) - 1))
        at_cov[f"{target:.2f}"] = float(risks[idx])

    return {
        "n": int(n),
        "base_risk": float(base_risk),
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": float(e_aurc),
        "failure_auroc": fail_auroc,
        "risk_at_coverage": at_cov,
        "curve_coverages": coverages.tolist(),
        "curve_risks": risks.tolist(),
    }


def selective_abstention_by_class(
    probs: np.ndarray,
    uncertainty: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    num_classes: int,
) -> dict[str, Any]:
    """Evaluate fixed ID-calibrated uncertainty threshold (accept iff uncertainty <= threshold)."""
    p = np.asarray(probs, dtype=np.float64)
    u = np.asarray(uncertainty, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    pred = np.argmax(p, axis=1)
    accepted = u <= float(threshold)
    n_acc = int(np.sum(accepted))
    coverage = float(n_acc / len(y))
    selective_acc = float(np.mean(pred[accepted] == y[accepted])) if n_acc > 0 else None
    selective_risk = float(1.0 - selective_acc) if selective_acc is not None else None
    abstain_err = int(np.sum((~accepted) & (pred != y)))
    abstain_corr = int(np.sum((~accepted) & (pred == y)))
    per_class_rej = []
    per_class_sel_acc = []
    for c in range(num_classes):
        mask_c = y == c
        n_c = int(np.sum(mask_c))
        acc_c = mask_c & accepted
        per_class_rej.append(float(np.mean(~accepted[mask_c])) if n_c > 0 else None)
        per_class_sel_acc.append(
            float(np.mean(pred[acc_c] == y[acc_c])) if int(np.sum(acc_c)) > 0 else None
        )
    return {
        "threshold": float(threshold),
        "coverage": coverage,
        "accepted_count": n_acc,
        "rejected_count": int(len(y) - n_acc),
        "selective_accuracy": selective_acc,
        "selective_risk": selective_risk,
        "rejected_errors": abstain_err,
        "rejected_correct": abstain_corr,
        "per_class_rejection_rate": per_class_rej,
        "per_class_selective_accuracy": per_class_sel_acc,
    }


def high_confidence_errors(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    thresholds: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> dict[str, dict[str, Any]]:
    """Measure silent high-confidence error counts and rates."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    wrong = pred != y
    n = float(len(y))
    n_wrong = int(np.sum(wrong))
    out: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        hc = conf >= thr
        hc_err = hc & wrong
        out[f"{thr:.2f}"] = {
            "count": int(np.sum(hc_err)),
            "fraction_of_all": float(np.sum(hc_err) / n),
            "fraction_of_errors": float(np.sum(hc_err) / n_wrong) if n_wrong > 0 else 0.0,
            "fraction_of_high_conf": float(np.sum(hc_err) / np.sum(hc)) if int(np.sum(hc)) > 0 else 0.0,
        }
    return out


def paired_transition_profile(
    nom_probs: np.ndarray,
    shift_probs: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int = 3,
    high_conf_thr: float = 0.80,
) -> dict[str, Any]:
    """Paired clean-to-shifted transition diagnostics on matched simulated sources.

    Expects rows of ``nom_probs``, ``shift_probs``, and ``y_true`` to refer to the
    exact same ordered ``(group, true_label)`` source pairs.
    """
    pn = np.asarray(nom_probs, dtype=np.float64)
    ps = np.asarray(shift_probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if pn.shape != ps.shape or len(pn) != len(y):
        raise ValueError("Paired nominal, shifted, and label arrays must match exactly")

    pred_n = np.argmax(pn, axis=1)
    pred_s = np.argmax(ps, axis=1)
    conf_n = np.max(pn, axis=1)
    conf_s = np.max(ps, axis=1)

    corr_n = pred_n == y
    corr_s = pred_s == y
    flipped = pred_n != pred_s

    c_to_c = int(np.sum(corr_n & corr_s))
    c_to_i = int(np.sum(corr_n & ~corr_s))
    i_to_c = int(np.sum(~corr_n & corr_s))
    i_to_i = int(np.sum(~corr_n & ~corr_s))
    i_to_i_same = int(np.sum(~corr_n & ~corr_s & (pred_n == pred_s)))
    i_to_i_diff = int(np.sum(~corr_n & ~corr_s & (pred_n != pred_s)))

    # Transition matrix: rows = nominal pred, cols = shifted pred
    trans_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for a, b in zip(pred_n, pred_s):
        trans_mat[a, b] += 1

    # Persistent confident errors: wrong in BOTH nominal & shifted with conf >= thr in BOTH
    persistent_hc_err = int(np.sum((~corr_n) & (~corr_s) & (conf_n >= high_conf_thr) & (conf_s >= high_conf_thr)))
    # Newly induced confident errors: correct in nominal, wrong & high-conf in shifted
    induced_hc_err = int(np.sum(corr_n & (~corr_s) & (conf_s >= high_conf_thr)))
    # Confidence change stats
    delta_conf = conf_s - conf_n
    n = float(len(y))
    return {
        "n": int(len(y)),
        "flip_rate": float(np.mean(flipped)),
        "correct_to_correct": c_to_c,
        "correct_to_incorrect": c_to_i,
        "incorrect_to_correct": i_to_c,
        "incorrect_to_incorrect": i_to_i,
        "incorrect_to_incorrect_same_class": i_to_i_same,
        "incorrect_to_incorrect_diff_class": i_to_i_diff,
        "net_accuracy_delta": float((i_to_c - c_to_i) / n),
        "asymmetry_index": float((c_to_i - i_to_c) / (c_to_i + i_to_c)) if (c_to_i + i_to_c) > 0 else 0.0,
        "mean_conf_nominal": float(np.mean(conf_n)),
        "mean_conf_shifted": float(np.mean(conf_s)),
        "mean_delta_conf": float(np.mean(delta_conf)),
        "mean_delta_conf_on_c_to_i": float(np.mean(delta_conf[corr_n & ~corr_s])) if c_to_i > 0 else None,
        "mean_delta_conf_on_c_to_c": float(np.mean(delta_conf[corr_n & corr_s])) if c_to_c > 0 else None,
        "persistent_high_conf_errors": persistent_hc_err,
        "induced_high_conf_errors": induced_hc_err,
        "high_conf_threshold": float(high_conf_thr),
        "prediction_transition_matrix": trans_mat.tolist(),
        "mean_abs_prob_shift_tv": float(0.5 * np.mean(np.sum(np.abs(ps - pn), axis=1))),
    }
