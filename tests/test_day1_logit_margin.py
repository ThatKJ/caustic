"""Day 1 unit tests for logit margin uncertainty and scale-invariance properties."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caustic.calibration import logit_margin_uncertainty, uncertainty_scores_single
from caustic.metrics import binary_auroc, softmax


def test_logit_margin_uncertainty_known_values_and_direction() -> None:
    logits = np.array(
        [
            [5.0, 1.0, 0.0],    # margin = 4.0 -> unc = -4.0 (most certain)
            [2.0, 1.5, 0.0],    # margin = 0.5 -> unc = -0.5 (more uncertain)
            [1.0, 1.0, -3.0],   # tie margin = 0.0 -> unc = 0.0 (most uncertain)
        ]
    )
    unc = logit_margin_uncertainty(logits)
    np.testing.assert_allclose(unc, [-4.0, -0.5, 0.0], atol=1e-12)


def test_logit_margin_shift_invariant_and_scale_dependent() -> None:
    z = np.array([[2.0, 1.0, 0.0], [4.0, 1.0, 0.0]])
    # Adding a constant c preserves margin identically
    np.testing.assert_allclose(
        logit_margin_uncertainty(z + 100.0), logit_margin_uncertainty(z), atol=1e-12
    )
    # Multiplying by 2 doubles the raw margin magnitude (NOT scale-invariant!)
    np.testing.assert_allclose(
        logit_margin_uncertainty(2.0 * z), 2.0 * logit_margin_uncertainty(z), atol=1e-12
    )
    # Single-model AUROC ranking IS invariant to positive temperature scaling
    y_err = np.array([1, 0])
    assert binary_auroc(y_err, logit_margin_uncertainty(z)) == binary_auroc(
        y_err, logit_margin_uncertainty(z / 0.35)
    )


def test_logit_margin_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="K >= 2"):
        logit_margin_uncertainty(np.array([[1.0], [2.0]]))
    with pytest.raises(ValueError, match="shape"):
        logit_margin_uncertainty(np.array([1.0, 2.0, 3.0]))


def test_uncertainty_scores_single_backward_compatible() -> None:
    z = np.array([[3.0, 1.0, 0.0], [0.5, 0.4, 0.1]])
    p = softmax(z)
    base = uncertainty_scores_single(p)
    assert set(base.keys()) == {"msp_uncertainty", "margin_uncertainty", "entropy"}
    ext = uncertainty_scores_single(p, logits=z)
    assert "logit_margin_uncertainty" in ext
    assert math.isclose(float(ext["logit_margin_uncertainty"][0]), -2.0, abs_tol=1e-12)
