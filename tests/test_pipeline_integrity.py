"""Integration tests verifying saved CAUSTIC experiment artifacts and provenance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caustic.pipeline import verify_saved_results

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "results" / "metrics" / "caustic_results.json"
LOGITS_NPZ = ROOT / "results" / "logits" / "model1_logits.npz"
PARTITIONS_JSON = ROOT / "results" / "manifests" / "partitions.json"
EXTRACT_MANIFEST = ROOT / "results" / "manifests" / "extraction_manifest.json"


@pytest.mark.skipif(not RESULTS_JSON.exists(), reason="Experiment outputs not generated yet")
def test_saved_partitions_strictly_disjoint() -> None:
    part = json.loads(PARTITIONS_JSON.read_text(encoding="utf-8"))
    check = part["disjoint_check"]
    assert check["all_disjoint"] is True
    assert check["sizes"]["train_1800"] == 1800
    assert check["sizes"]["temp_cal"] == 1200
    assert check["sizes"]["cp_cal"] == 1200
    assert check["sizes"]["id_test"] == 1200
    assert all(v == 0 for v in check["pairwise_overlaps"].values())


@pytest.mark.skipif(not EXTRACT_MANIFEST.exists(), reason="Extraction manifest not generated yet")
def test_extraction_parity_against_shift360_predictions() -> None:
    em = json.loads(EXTRACT_MANIFEST.read_text(encoding="utf-8"))
    diffs = em["max_abs_parity_diff_vs_shift360"]
    for model_name, max_diff in diffs.items():
        assert max_diff < 1e-4, f"{model_name} parity diff {max_diff} exceeds tolerance"


@pytest.mark.skipif(not RESULTS_JSON.exists(), reason="Experiment outputs not generated yet")
def test_independent_metric_recalculation_matches_saved_json() -> None:
    rep = verify_saved_results(LOGITS_NPZ, RESULTS_JSON)
    assert rep["all_ok"] is True
    assert rep["failed_checks"] == 0
    assert rep["max_abs_diff"] < 1e-10


@pytest.mark.skipif(not LOGITS_NPZ.exists(), reason="Logits archive not generated yet")
def test_saved_logits_finite_and_paired() -> None:
    d = np.load(LOGITS_NPZ, allow_pickle=False)
    ref_g = d["bench_groups"]
    ref_y = d["bench_labels"]
    assert len(ref_g) == 300
    assert len(np.unique(ref_g)) == 100
    for c in (0, 1, 2):
        assert int(np.sum(ref_y == c)) == 100
    for k in d.files:
        if k.startswith("logits__"):
            assert np.all(np.isfinite(d[k])), f"Non-finite values in {k}"
