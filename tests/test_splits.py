"""Tests for dataset partition integrity and leakage prevention."""

from __future__ import annotations

import pytest

from caustic.provenance import verify_disjoint_sets


def test_verify_disjoint_sets_passes_clean_partitions() -> None:
    report = verify_disjoint_sets(
        {
            "train": {"a", "b"},
            "temp_cal": {"c", "d"},
            "cp_cal": {"e", "f"},
            "id_test": {"g", "h"},
            "shift_eval": {"i", "j"},
        }
    )
    assert report["all_disjoint"] is True
    assert all(v == 0 for v in report["pairwise_overlaps"].values())


def test_verify_disjoint_sets_catches_single_overlap() -> None:
    report = verify_disjoint_sets(
        {
            "train": {"a", "b"},
            "cp_cal": {"b", "c"},
            "eval": {"d", "e"},
        }
    )
    assert report["all_disjoint"] is False
    assert report["pairwise_overlaps"]["train__vs__cp_cal"] == 1
    assert report["pairwise_overlaps"]["cp_cal__vs__eval"] == 0


def test_verify_disjoint_sets_rejects_empty_missing_is_explicit() -> None:
    report = verify_disjoint_sets({"a": set(), "b": {"x"}})
    assert report["all_disjoint"] is True
    assert report["sizes"] == {"a": 0, "b": 1}
