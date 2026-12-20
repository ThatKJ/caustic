"""Tests for temperature scaling and ensemble uncertainty decompositions."""

from __future__ import annotations

import math

import numpy as np

from caustic.calibration import ensemble_uncertainty_decomposition, fit_temperature_scaling
from caustic.metrics import nll_score, softmax


def test_temperature_scaling_recovers_overconfidence_and_preserves_argmax() -> None:
    rng = np.random.default_rng(42)
    n, k = 3000, 3
    true_logits = rng.normal(0.0, 1.2, size=(n, k))
    true_probs = softmax(true_logits, 1.0)
    # Sample labels from true well-calibrated distribution
    cdf = np.cumsum(true_probs, axis=1)
    u = rng.uniform(size=(n, 1))
    y = (u > cdf).sum(axis=1)

    # Artificially sharpen logits by factor 3.0 (true optimal T = 3.0)
    overconf_logits = true_logits * 3.0
    t_hat = fit_temperature_scaling(overconf_logits, y, t_min=0.1, t_max=10.0)
    assert 2.6 < t_hat < 3.4, f"Expected T near 3.0, got {t_hat}"

    p_raw = softmax(overconf_logits, 1.0)
    p_ts = softmax(overconf_logits, t_hat)
    assert nll_score(p_ts, y) < nll_score(p_raw, y)
    np.testing.assert_array_equal(np.argmax(p_raw, axis=1), np.argmax(p_ts, axis=1))


def test_ensemble_decomposition_agrees_vs_disagrees() -> None:
    # Identical members -> zero epistemic mutual information & zero vote disagreement
    p_same = np.stack([np.array([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]])] * 4, axis=0)
    d_same = ensemble_uncertainty_decomposition(p_same)
    np.testing.assert_allclose(d_same["mutual_information"], 0.0, atol=1e-12)
    np.testing.assert_allclose(d_same["vote_disagreement"], 0.0, atol=1e-12)
    np.testing.assert_allclose(d_same["total_entropy"], d_same["expected_entropy"], atol=1e-12)

    # Conflicting confident members -> high mutual information, low expected entropy
    p_conflict = np.array(
        [
            [[0.98, 0.01, 0.01]],
            [[0.01, 0.98, 0.01]],
            [[0.01, 0.01, 0.98]],
        ]
    )
    d_conf = ensemble_uncertainty_decomposition(p_conflict)
    assert float(d_conf["total_entropy"][0]) > 0.99
    assert float(d_conf["expected_entropy"][0]) < 0.15
    assert float(d_conf["mutual_information"][0]) > 0.85
    assert math.isclose(float(d_conf["vote_disagreement"][0]), 2 / 3, rel_tol=1e-12)
