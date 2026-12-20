"""Tests for from-scratch Split Conformal Prediction (LAC, APS, Mondrian)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caustic.conformal import (
    _finite_sample_quantile,
    evaluate_conformal_sets,
    fit_split_conformal,
    predict_conformal_sets,
)
from caustic.metrics import softmax


def test_finite_sample_quantile_exact_formula() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    # n=9, alpha=0.10 -> ceil(10 * 0.9) = 9 -> 9th element = 0.9
    assert math.isclose(_finite_sample_quantile(scores, 0.10), 0.9, abs_tol=1e-12)
    # n=9, alpha=0.05 -> ceil(10 * 0.95) = 10 > 9 -> +inf
    assert math.isinf(_finite_sample_quantile(scores, 0.05))


def test_exchangeable_split_conformal_hits_nominal_coverage() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test, k = 1000, 2000, 3
    logits_all = rng.normal(0.0, 1.5, size=(n_cal + n_test, k))
    probs_all = softmax(logits_all)
    cdf = np.cumsum(probs_all, axis=1)
    y_all = (rng.uniform(size=(n_cal + n_test, 1)) > cdf).sum(axis=1)

    p_cal, y_cal = probs_all[:n_cal], y_all[:n_cal]
    p_test, y_test = probs_all[n_cal:], y_all[n_cal:]

    for method in ("lac", "aps", "mondrian_lac"):
        cal = fit_split_conformal(p_cal, y_cal, alpha=0.10, method=method)
        sets = predict_conformal_sets(cal, p_test)
        ev = evaluate_conformal_sets(sets, y_test, target_coverage=0.90)
        assert 0.87 <= ev["empirical_coverage"] <= 0.94, f"{method}: {ev['empirical_coverage']}"


def test_shifted_labels_cause_conformal_undercoverage() -> None:
    # Calibrated on sharp, accurate probabilities -> small qhat
    p_cal = np.array([[0.95, 0.03, 0.02]] * 100)
    y_cal = np.zeros(100, dtype=np.int64)
    cal = fit_split_conformal(p_cal, y_cal, alpha=0.10, method="lac")
    # Shifted test: model remains 95% confident on class 0, but true label is class 2
    p_shift = np.array([[0.95, 0.03, 0.02]] * 50)
    y_shift = np.full(50, 2, dtype=np.int64)
    ev = evaluate_conformal_sets(predict_conformal_sets(cal, p_shift), y_shift, target_coverage=0.90)
    assert ev["empirical_coverage"] == 0.0
    assert ev["coverage_gap"] == -0.90


def test_mondrian_protects_rare_hard_class_under_exchangeability() -> None:
    rng = np.random.default_rng(7)
    # Class 0 easy (0.95), class 1 hard (0.55)
    p0 = np.tile([0.95, 0.05], (200, 1))
    p1 = np.tile([0.45, 0.55], (200, 1))
    p_cal = np.vstack([p0, p1]) + rng.normal(0.0, 0.01, size=(400, 2))
    p_cal = np.clip(p_cal, 1e-4, 1.0)
    p_cal /= p_cal.sum(axis=1, keepdims=True)
    y_cal = np.array([0] * 200 + [1] * 200)

    cal_lac = fit_split_conformal(p_cal, y_cal, alpha=0.10, method="lac")
    cal_mon = fit_split_conformal(p_cal, y_cal, alpha=0.10, method="mondrian_lac")
    ev_mon = evaluate_conformal_sets(
        predict_conformal_sets(cal_mon, p_cal), y_cal, target_coverage=0.90
    )
    assert all(c >= 0.89 for c in ev_mon["per_class_coverage"])
    assert cal_mon["qhats"][1] > cal_lac["qhats"][1] if "qhats" in cal_lac else cal_mon["qhats"][1] > cal_lac["qhat"]


def test_aps_never_emits_empty_sets_even_when_hyperconfident_wrong() -> None:
    # Calibration has modest uncertainty (qhat > 0)
    p_cal = np.array([[0.70, 0.20, 0.10]] * 80 + [[0.45, 0.40, 0.15]] * 20)
    y_cal = np.array([0] * 80 + [1] * 20)
    cal = fit_split_conformal(p_cal, y_cal, alpha=0.10, method="aps", randomize=False)
    # Shifted test is hyper-confident (0.999) on a single class -> top-1 must STILL be included
    p_shift = np.array([[0.999, 0.0005, 0.0005]] * 50)
    sets = predict_conformal_sets(cal, p_shift)
    sizes = np.sum(sets, axis=1)
    assert np.all(sizes >= 1), f"APS emitted empty sets: {sizes}"


def test_conformal_invalid_alpha_raises() -> None:
    with pytest.raises(ValueError):
        fit_split_conformal(np.array([[0.8, 0.2]]), np.array([0]), alpha=1.2)
