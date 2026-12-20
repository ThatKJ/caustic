"""Known-answer synthetic tests for reliability, calibration, and selective-prediction metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caustic.metrics import (
    binary_auroc,
    brier_score,
    classwise_ece,
    expected_calibration_error,
    high_confidence_errors,
    macro_f1,
    nll_score,
    predictive_entropy,
    risk_coverage_curve,
    selective_abstention_by_class,
    softmax,
)


def test_softmax_stability_and_normalization() -> None:
    logits = np.array([[1000.0, 1001.0, 999.0], [-500.0, -500.0, -500.0]])
    probs = softmax(logits)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(probs[1], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)


def test_softmax_rejects_nonpositive_temperature() -> None:
    with pytest.raises(ValueError, match="positive"):
        softmax(np.array([[1.0, 0.0]]), temperature=0.0)


def test_nll_and_brier_known_values() -> None:
    probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    y = np.array([0, 1])
    assert math.isclose(nll_score(probs, y), -0.5 * (math.log(0.8) + math.log(0.7)), rel_tol=1e-12)
    # Row 0: (0.8-1)^2 + 0.1^2 + 0.1^2 = 0.06; Row 1: 0.2^2 + (0.7-1)^2 + 0.1^2 = 0.14
    assert math.isclose(brier_score(probs, y), 0.10, rel_tol=1e-12)


def test_predictive_entropy_bounds() -> None:
    p_uniform = np.array([[1 / 3, 1 / 3, 1 / 3]])
    p_certain = np.array([[1.0, 0.0, 0.0]])
    assert math.isclose(float(predictive_entropy(p_uniform, normalized=True)[0]), 1.0, rel_tol=1e-9)
    assert float(predictive_entropy(p_certain, normalized=True)[0]) < 1e-10


def test_ece_zero_when_perfectly_calibrated_and_exact_when_miscalibrated() -> None:
    # 10 predictions all at conf=0.80, exactly 8 correct -> ECE = 0.0
    probs = np.array([[0.8, 0.2]] * 10)
    y = np.array([0] * 8 + [1] * 2)
    res = expected_calibration_error(probs, y, n_bins=10)
    assert math.isclose(res["ece"], 0.0, abs_tol=1e-12)
    assert math.isclose(res["signed_confidence_gap"], 0.0, abs_tol=1e-12)

    # 10 predictions all at conf=0.90, only 5 correct -> ECE = 0.40, overconf = +0.40
    probs2 = np.array([[0.9, 0.1]] * 10)
    y2 = np.array([0] * 5 + [1] * 5)
    res2 = expected_calibration_error(probs2, y2, n_bins=10)
    assert math.isclose(res2["ece"], 0.40, abs_tol=1e-12)
    assert math.isclose(res2["signed_confidence_gap"], 0.40, abs_tol=1e-12)


def test_classwise_ece_detects_asymmetric_errors() -> None:
    probs = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    y = np.array([0, 1])
    cw = classwise_ece(probs, y, n_bins=10)
    assert cw["mean_cw_ece"] > 0.25
    assert len(cw["per_class_cw_ece"]) == 3


def test_binary_auroc_exact_and_ties() -> None:
    assert binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert binary_auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert binary_auroc(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert binary_auroc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])) is None


def test_risk_coverage_perfect_constant_and_reversed() -> None:
    # Perfect ranking: all 4 correct have lower uncertainty than 2 errors
    correct = np.array([1, 1, 1, 1, 0, 0])
    unc_perfect = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    rc = risk_coverage_curve(correct, unc_perfect)
    assert math.isclose(rc["e_aurc"], 0.0, abs_tol=1e-12)
    assert rc["failure_auroc"] == 1.0
    assert rc["risk_at_coverage"]["0.50"] == 0.0

    # Constant uncertainty -> flat risk equal to base error rate everywhere
    unc_flat = np.full(6, 0.5)
    rc_flat = risk_coverage_curve(correct, unc_flat)
    assert math.isclose(rc_flat["aurc"], 2 / 6, abs_tol=1e-12)
    assert math.isclose(rc_flat["failure_auroc"], 0.5, abs_tol=1e-12)

    # Reversed uncertainty (confident wrong!) -> worse than random, AUROC = 0.0
    unc_rev = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2])
    rc_rev = risk_coverage_curve(correct, unc_rev)
    assert rc_rev["failure_auroc"] == 0.0
    assert rc_rev["e_aurc"] > rc_flat["e_aurc"]


def test_selective_abstention_and_hc_errors() -> None:
    probs = np.array([[0.95, 0.05], [0.90, 0.10], [0.55, 0.45], [0.52, 0.48]])
    y = np.array([0, 1, 0, 1])  # row 1 is high-conf wrong; row 3 is low-conf wrong
    unc = 1.0 - probs.max(axis=1)
    ab = selective_abstention_by_class(probs, unc, y, threshold=0.20, num_classes=2)
    assert ab["accepted_count"] == 2
    assert ab["rejected_count"] == 2
    assert math.isclose(ab["selective_accuracy"], 0.5, abs_tol=1e-12)
    hc = high_confidence_errors(probs, y, thresholds=(0.80, 0.92))
    assert hc["0.80"]["count"] == 1
    assert hc["0.92"]["count"] == 0


def test_macro_f1_known_case() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    yh = np.array([0, 1, 1, 1, 2, 2])
    mf1, pc = macro_f1(y, yh, 3)
    assert math.isclose(pc[0], 2 / 3, rel_tol=1e-12)
    assert math.isclose(pc[1], 4 / 5, rel_tol=1e-12)
    assert math.isclose(pc[2], 1.0, rel_tol=1e-12)
    assert math.isclose(mf1, (2 / 3 + 4 / 5 + 1.0) / 3, rel_tol=1e-12)


def test_metric_input_validation_rejects_misaligned() -> None:
    with pytest.raises(ValueError, match="aligned"):
        nll_score(np.array([[0.5, 0.5]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="aligned"):
        brier_score(np.array([[0.5, 0.5]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="aligned"):
        expected_calibration_error(np.array([[0.5, 0.5]]), np.array([0, 1]))


def test_auroc_decomposition_exact_simpson_reversal() -> None:
    from caustic.metrics import decompose_auroc_within_vs_cross

    # Class 0: all correct (high score 0.8..0.9). Class 1: mostly errors, but error score > correct score!
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_err = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    scores = np.array([0.80, 0.82, 0.85, 0.90, 0.10, 0.20, 0.25, 0.30])
    dec = decompose_auroc_within_vs_cross(y_true, y_err, scores, num_classes=2)
    assert dec["reconstruction_error"] < 1e-12
    assert dec["within_auroc"] == 1.0
    assert dec["cross_auroc"] == 0.0
    assert dec["pooled_auroc"] < 0.5
    assert dec["simpson_reversal"] is True


def test_wilson_and_holm_bonferroni() -> None:
    from caustic.stats import holm_bonferroni_adjust, wilson_interval_95

    w0 = wilson_interval_95(0, 100)
    assert w0["ci95_low"] == 0.0 and 0.02 < w0["ci95_high"] < 0.06
    w100 = wilson_interval_95(100, 100)
    assert w100["ci95_high"] == 1.0 and 0.94 < w100["ci95_low"] < 0.98
    w50 = wilson_interval_95(50, 100)
    assert 0.39 < w50["ci95_low"] < 0.42 and 0.58 < w50["ci95_high"] < 0.61

    adj = holm_bonferroni_adjust({"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.20})
    assert math.isclose(adj["a"], 0.04, abs_tol=1e-12)
    assert math.isclose(adj["b"], 0.06, abs_tol=1e-12)
    assert math.isclose(adj["c"], 0.08, abs_tol=1e-12)
    assert math.isclose(adj["d"], 0.20, abs_tol=1e-12)
