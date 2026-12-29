"""Unit tests for CAUSTIC Days 2-5 scientific diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from caustic.diagnostics import (
    class_stratified_abstention,
    conformal_alpha_sweep,
    holm_bonferroni,
    mann_whitney_decomposition,
    multi_bin_calibration_audit,
    paired_transition_summary,
    temperature_shift_sensitivity,
    wilson_ci,
)


def test_mann_whitney_decomposition_simpsons_paradox():
    # Toy 6-point dataset where within-group AUROC = 1.0 yet pooled AUROC < 0.5
    # Group 0: neg=0.0, pos=0.2; Group 1: neg=0.8, pos=1.0
    # Wait: add imbalance so cross-group flips pooled below 0.5:
    # Group 0 (3 neg at 10.0, 1 pos at 11.0); Group 1 (1 neg at 0.0, 3 pos at 1.0)
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    s = np.array([10.0, 10.0, 10.0, 11.0, 0.0, 1.0, 1.0, 1.0])
    g = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    res = mann_whitney_decomposition(y, s, g)
    assert res["within_auroc"] == pytest.approx(1.0)
    assert res["cross_auroc"] < 0.2
    assert res["pooled_auroc"] < 0.5
    assert res["identity_error"] < 1e-12


def test_wilson_ci_boundaries_and_holm():
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0 and 0.03 < hi0 < 0.05
    lo1, hi1 = wilson_ci(100, 100)
    assert hi1 == 1.0 and 0.95 < lo1 < 0.97

    adj = holm_bonferroni([0.04, 0.005, 0.02, 0.20])
    assert adj == pytest.approx([0.08, 0.02, 0.06, 0.20])


def test_multi_bin_calibration_and_temp_sensitivity():
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=(200, 3))
    labels = np.argmax(logits, axis=1)
    # Flip 20% labels deterministically so NLL is finite
    labels[::5] = (labels[::5] + 1) % 3
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    audit = multi_bin_calibration_audit(p, labels, bin_counts=(5, 10))
    assert set(audit["by_n_bins"]) == {"5", "10"}
    assert 0.0 <= audit["by_n_bins"]["10"]["ece"] <= 1.0

    ts = temperature_shift_sensitivity(logits[:100], labels[:100], {"eval": (logits[100:], labels[100:])})
    assert ts["temperature"] > 0.0
    assert ts["conditions"]["eval"]["accuracy_unchanged"] is True


def test_conformal_alpha_sweep_and_no_empty_u0():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=120)
    y = rng.integers(0, 3, size=120)
    res = conformal_alpha_sweep(probs[:60], y[:60], {"eval": (probs[60:], y[60:])}, alphas=(0.10,))
    assert res["alphas"]["0.10"]["aps_u0"]["conditions"]["eval"]["empty_rate"] == 0.0
    assert "aps_rand" in res["alphas"]["0.10"]


def test_class_stratified_abstention_and_paired_accounting():
    probs = np.array([
        [0.9, 0.05, 0.05],
        [0.6, 0.3, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
    ])
    y = np.array([0, 0, 1, 2])
    unc = 1.0 - probs.max(axis=1)
    ab = class_stratified_abstention(probs, y, unc, threshold=0.35)
    assert ab["per_class"]["no_sub"]["rejection_rate"] == pytest.approx(0.5)
    assert ab["per_class"]["cdm"]["rejection_rate"] == pytest.approx(0.0)

    shift_probs = probs.copy()
    shift_probs[0] = [0.2, 0.7, 0.1]  # C -> I
    tr = paired_transition_summary(probs, shift_probs, y)
    assert tr["c_to_i"] == 1
    assert tr["i_to_c"] == 0
    assert tr["asymmetry_index"] == pytest.approx(1.0)
    assert tr["accounting_error"] < 1e-12


def test_aps_rand_uses_independent_seeds():
    rng = np.random.default_rng(123)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=120)
    y = rng.integers(0, 3, size=120)
    res = conformal_alpha_sweep(
        probs[:60],
        y[:60],
        {"id_like": (probs[60:], y[60:]), "other": (probs[60:], y[60:])},
        alphas=(0.10,),
        randomize_seed=42,
    )
    assert res["randomize_seed_cal"] == 42
    assert res["randomize_seeds_eval"]["id_like"] != 42
    assert res["randomize_seeds_eval"]["other"] != res["randomize_seeds_eval"]["id_like"]
    cond = res["alphas"]["0.10"]["aps_rand"]["conditions"]["id_like"]
    assert cond["eval_seed"] == res["randomize_seeds_eval"]["id_like"]
    lo, hi = cond["marginal_wilson_ci95"]
    assert 0.0 <= lo <= cond["marginal_coverage"] <= hi <= 1.0


def test_monte_carlo_exchangeable_conformal_coverage():
    from caustic.conformal import fit_split_conformal, predict_conformal_sets

    rng = np.random.default_rng(2026)
    alpha = 0.10
    n_cal, n_test, n_trials = 100, 100, 200
    cov_lac, cov_aps0, emp_aps0 = [], [], []
    for _ in range(n_trials):
        p = rng.dirichlet([2.0, 2.0, 2.0], size=n_cal + n_test)
        y = np.array([rng.choice(3, p=row) for row in p], dtype=np.int64)
        cal_l = fit_split_conformal(p[:n_cal], y[:n_cal], alpha=alpha, method="lac")
        cal_a = fit_split_conformal(p[:n_cal], y[:n_cal], alpha=alpha, method="aps", randomize=False)
        sl = predict_conformal_sets(cal_l, p[n_cal:])
        sa = predict_conformal_sets(cal_a, p[n_cal:])
        cov_lac.append(float(np.mean(sl[np.arange(n_test), y[n_cal:]])))
        cov_aps0.append(float(np.mean(sa[np.arange(n_test), y[n_cal:]])))
        emp_aps0.append(float(np.mean(sa.sum(axis=1) == 0)))
    assert np.mean(cov_lac) >= 1.0 - alpha - 0.015
    assert np.mean(cov_aps0) >= 1.0 - alpha - 0.015
    assert max(emp_aps0) == 0.0
