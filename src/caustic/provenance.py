"""Dataset provenance, SHA-256 verification, and leak-free partition construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_dir_digest(file_paths: list[Path]) -> str:
    """Compute deterministic digest matching Shift360 format: '<sha256>  <name>\\n'."""
    entries = sorted((p.name, sha256_file(p)) for p in file_paths)
    payload = "".join(f"{sha}  {name}\n" for name, sha in entries).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_disjoint_sets(name_to_shas: dict[str, set[str]]) -> dict[str, Any]:
    """Assert pairwise SHA-256 disjointness across named dataset partitions."""
    names = list(name_to_shas.keys())
    overlaps: dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            count = len(name_to_shas[a] & name_to_shas[b])
            overlaps[f"{a}__vs__{b}"] = count
    disjoint = all(v == 0 for v in overlaps.values())
    return {
        "sizes": {k: len(v) for k, v in name_to_shas.items()},
        "pairwise_overlaps": overlaps,
        "all_disjoint": disjoint,
    }


def build_nominal_partitions(
    raw_pool_dir: Path,
    train_dir: Path,
    benchmark_manifest_path: Path,
    classes: tuple[str, ...],
    *,
    split_seed: int = 20261213,
    temp_cal_per_class: int = 400,
    cp_cal_per_class: int = 400,
    id_test_per_class: int = 400,
    partition_shuffle_seed: int = 20261221,
) -> dict[str, Any]:
    """Build strictly disjoint train / temp_cal / cp_cal / id_test / benchmark partitions.

    Reconstructs the exact Shift360 ``train_1800`` rule
    (``sorted(files[i] for i in perm[:2400])[:600]`` per class) and draws the
    three non-overlapping nominal evaluation/calibration slices exclusively from
    ``perm[2400:]`` (1,200 unseen nominal images per class).
    """
    train_paths = sorted(train_dir.rglob("*.npy"))
    train_shas = {sha256_file(p) for p in train_paths}

    manifest = json.loads(benchmark_manifest_path.read_text(encoding="utf-8"))
    bench_records = manifest.get("images", [])
    bench_shas = {rec["sha256"] for rec in bench_records}

    required_pool = temp_cal_per_class + cp_cal_per_class + id_test_per_class
    partitions: dict[str, list[dict[str, Any]]] = {
        "temp_cal": [],
        "cp_cal": [],
        "id_test": [],
    }
    part_shas: dict[str, set[str]] = {
        "train_1800": train_shas,
        "benchmark_11cond": bench_shas,
        "temp_cal": set(),
        "cp_cal": set(),
        "id_test": set(),
    }

    for class_idx, cls_name in enumerate(classes):
        files = sorted((raw_pool_dir / cls_name).glob("*.npy"))
        if len(files) < 2400 + required_pool:
            raise ValueError(
                f"Class {cls_name!r} has {len(files)} files; need at least {2400 + required_pool}"
            )
        rng_split = np.random.default_rng(split_seed)
        perm = rng_split.permutation(len(files))
        train_selected = sorted(files[i] for i in perm[:2400])[:600]
        train_sel_shas = {sha256_file(p) for p in train_selected}
        missing_train = train_sel_shas - train_shas
        if missing_train:
            raise RuntimeError(
                f"Reconstructed train selection for {cls_name!r} differs from {train_dir}: "
                f"{len(missing_train)} missing hashes"
            )

        pool_files = sorted(files[i] for i in perm[2400:])
        rng_part = np.random.default_rng(partition_shuffle_seed + class_idx)
        pool_perm = rng_part.permutation(len(pool_files))
        shuffled = [pool_files[i] for i in pool_perm]

        slices = {
            "temp_cal": shuffled[:temp_cal_per_class],
            "cp_cal": shuffled[temp_cal_per_class : temp_cal_per_class + cp_cal_per_class],
            "id_test": shuffled[
                temp_cal_per_class + cp_cal_per_class : temp_cal_per_class
                + cp_cal_per_class
                + id_test_per_class
            ],
        }
        for part_name, slice_files in slices.items():
            for fp in sorted(slice_files):
                digest = sha256_file(fp)
                partitions[part_name].append(
                    {
                        "rel_path": f"{cls_name}/{fp.name}",
                        "filename": fp.name,
                        "label_name": cls_name,
                        "true_label": class_idx,
                        "sha256": digest,
                    }
                )
                part_shas[part_name].add(digest)

    disjoint_report = verify_disjoint_sets(part_shas)
    if not disjoint_report["all_disjoint"]:
        raise RuntimeError(f"Partition leakage detected: {disjoint_report['pairwise_overlaps']}")

    return {
        "split_seed": split_seed,
        "partition_shuffle_seed": partition_shuffle_seed,
        "benchmark_manifest_sha256": sha256_file(benchmark_manifest_path),
        "train_canonical_digest": canonical_dir_digest(train_paths),
        "disjoint_check": disjoint_report,
        "partitions": partitions,
    }
