"""Tests for paired transition diagnostics, cluster bootstrap, and Student-t intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caustic.metrics import paired_transition_profile
from caustic.stats import paired_group_bootstrap, student_t_interval_95


def test_paired_transition_accounting_exact() -> None:
    y = np.array([0, 0, 1, 1, 2])
    nom_p = np.array(
        [
            [0.9, 0.05, 0.05],  # C (0) -> C (0)
            [0.9, 0.05, 0.05],  # C (0) -> I (1) high-conf induced err
            [0.85, 0.1, 0.05],  # I (0) -> C (1)
            [0.85, 0.1, 0.05],  # I (0) -> I (0) persistent HC err
            [0.1, 0.85, 0.05],  # I (1) -> I (0) changed wrong class
        ]
    )
    shift_p = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.1, 0.8, 0.1],
            [0.9, 0.05, 0.05],
            [0.9, 0.05, 0.05],
        ]
    )
    pt = paired_transition_profile(nom_p, shift_p, y, num_classes=3, high_conf_thr=0.80)
    assert pt["correct_to_correct"] == 1
    assert pt["correct_to_incorrect"] == 1
    assert pt["incorrect_to_correct"] == 1
    assert pt["incorrect_to_incorrect"] == 2
    assert pt["incorrect_to_incorrect_same_class"] == 1
    assert pt["incorrect_to_incorrect_diff_class"] == 1
    assert pt["persistent_high_conf_errors"] == 2
    assert pt["induced_high_conf_errors"] == 1
    assert math.isclose(pt["net_accuracy_delta"], 0.0, abs_tol=1e-12)
    assert math.isclose(pt["flip_rate"], 3 / 5, abs_tol=1e-12)
    assert sum(sum(r) for r in pt["prediction_transition_matrix"]) == 5


def test_paired_transition_rejects_misaligned_shapes() -> None:
    with pytest.raises(ValueError, match="match exactly"):
        paired_transition_profile(np.zeros((3, 3)), np.zeros((2, 3)), np.zeros(3, dtype=int))


def test_cluster_bootstrap_deterministic_and_student_t_exact() -> None:
    groups = np.repeat(np.arange(20), 3)
    vals = np.linspace(0.0, 1.0, 60)
    b1 = paired_group_bootstrap(groups, lambda idx: float(np.mean(vals[idx])), n_boot=500, seed=42)
    b2 = paired_group_bootstrap(groups, lambda idx: float(np.mean(vals[idx])), n_boot=500, seed=42)
    assert b1 == b2
    assert b1["ci95_low"] <= b1["point"] <= b1["ci95_high"]

    t_res = student_t_interval_95([0.70, 0.72, 0.74, 0.76, 0.78])
    assert math.isclose(t_res["mean"], 0.74, abs_tol=1e-12)
    assert t_res["ci95_low"] < 0.74 < t_res["ci95_high"]
