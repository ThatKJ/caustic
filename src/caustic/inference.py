"""Read-only checkpoint loader and exact raw-logit extractor for CNN seeds and radial baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from caustic.metrics import softmax
from caustic.provenance import sha256_file


def _build_plain_cnn(
    in_channels: int,
    num_classes: int,
    depths: list[int],
    widths: list[int],
    dropout: float = 0.0,
):
    """Build the VGG-like plain CNN matching DeepLense-AI-Scientist ``cnn_medium_s4``."""
    import torch.nn as nn

    layers: list[nn.Module] = []
    cin = int(in_channels)
    for depth, width in zip(depths, widths):
        for _ in range(depth):
            layers.extend(
                [
                    nn.Conv2d(cin, width, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ]
            )
            cin = width
        layers.append(nn.MaxPool2d(2))
    layers.extend(
        [
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(widths[-1], int(num_classes)),
        ]
    )
    return nn.Sequential(*layers)


def _select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_npy_stack(paths: list[Path]) -> np.ndarray:
    arrays = [np.load(p, allow_pickle=False).astype(np.float32) for p in paths]
    return np.stack(arrays, axis=0)


def _radial_features(images: np.ndarray, bin_width: float = 3.0) -> np.ndarray:
    arr = np.asarray(images, dtype=np.float64)
    _, h, w = arr.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.indices((h, w), dtype=np.float64)
    radius = np.hypot(yy - cy, xx - cx)
    bins = (radius // bin_width).astype(np.int64).ravel()
    n_bins = int(bins.max()) + 1
    counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    feats = np.empty((arr.shape[0], n_bins), dtype=np.float64)
    for i in range(arr.shape[0]):
        feats[i] = np.bincount(bins, weights=arr[i].ravel(), minlength=n_bins) / counts
    return feats


def _infer_cnn_logits(
    model,
    images: np.ndarray,
    mean: float,
    std: float,
    device,
    batch_size: int = 64,
) -> np.ndarray:
    import torch

    model.eval()
    normed = (images - float(mean)) / float(std)
    out = []
    with torch.no_grad():
        for i in range(0, len(normed), batch_size):
            batch = torch.from_numpy(normed[i : i + batch_size]).unsqueeze(1).to(device)
            logits = model(batch).detach().cpu().numpy().astype(np.float64)
            out.append(logits)
    return np.concatenate(out, axis=0)


def _infer_radial_scores(rb: dict[str, np.ndarray], images: np.ndarray) -> np.ndarray:
    feats = _radial_features(images, bin_width=float(rb["bin_width"]))
    z = np.column_stack(
        [
            (feats - rb["mean"]) / rb["std"],
            np.ones(len(feats), dtype=np.float64),
        ]
    )
    return z @ rb["weights"]


def extract_all_logits(
    cfg: dict[str, Any],
    partition_bundle: dict[str, Any],
    out_npz_path: Path,
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Extract raw logits/scores across all partitions and benchmark conditions.

    Reads frozen checkpoints read-only, saves a single compact compressed ``.npz``
    containing exact raw logits (float64) for all 5 CNN seeds + radial ridge baseline,
    and cross-checks softmax probabilities against existing saved Shift360 predictions.
    """
    import torch

    device = _select_device()
    classes = tuple(cfg["classes"])
    conditions = tuple(cfg["conditions"])
    seeds = list(cfg["sources"]["seeds"])
    ckpt_dir = Path(cfg["sources"]["checkpoints_dir"])
    bench_dir = Path(cfg["sources"]["benchmark_dir"])
    existing_eval_dir = Path(cfg["sources"]["existing_eval_dir"])

    bench_manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    for rec in bench_manifest["images"]:
        if rec["condition"] in by_cond:
            by_cond[rec["condition"]].append(rec)

    # Canonical paired ordering inside every condition: sorted by (group, class_idx)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    bench_images: dict[str, np.ndarray] = {}
    bench_labels: dict[str, np.ndarray] = {}
    bench_groups: dict[str, np.ndarray] = {}
    bench_paths: dict[str, list[str]] = {}
    bench_shas: dict[str, list[str]] = {}
    for cond in conditions:
        recs = sorted(by_cond[cond], key=lambda r: (int(r["group"]), class_to_idx[r["label"]]))
        paths = [bench_dir / r["path"] for r in recs]
        bench_images[cond] = _load_npy_stack(paths)
        bench_labels[cond] = np.array([class_to_idx[r["label"]] for r in recs], dtype=np.int64)
        bench_groups[cond] = np.array([int(r["group"]) for r in recs], dtype=np.int64)
        bench_paths[cond] = [r["path"] for r in recs]
        bench_shas[cond] = [r["sha256"] for r in recs]

    # Verify strict paired alignment across all conditions
    ref_g = bench_groups["nominal"]
    ref_y = bench_labels["nominal"]
    for cond in conditions:
        if not (np.array_equal(bench_groups[cond], ref_g) and np.array_equal(bench_labels[cond], ref_y)):
            raise RuntimeError(f"Paired alignment broken between nominal and {cond}")

    # Load nominal calibration / ID test partitions
    raw_pool_dir = Path(cfg["sources"]["raw_pool_dir"])
    part_images: dict[str, np.ndarray] = {}
    part_labels: dict[str, np.ndarray] = {}
    part_shas: dict[str, list[str]] = {}
    for part_name in ("temp_cal", "cp_cal", "id_test"):
        recs = partition_bundle["partitions"][part_name]
        paths = [
            Path(r["path"]) if "path" in r else (raw_pool_dir / r["rel_path"]) for r in recs
        ]
        part_images[part_name] = _load_npy_stack(paths)
        part_labels[part_name] = np.array([int(r["true_label"]) for r in recs], dtype=np.int64)
        part_shas[part_name] = [r["sha256"] for r in recs]

    arrays: dict[str, np.ndarray] = {
        "bench_groups": ref_g,
        "bench_labels": ref_y,
        "bench_shas_nominal": np.array(bench_shas["nominal"]),
        "bench_paths_nominal": np.array(bench_paths["nominal"]),
    }
    for cond in conditions:
        arrays[f"bench_paths__{cond}"] = np.array(bench_paths[cond])
        arrays[f"bench_shas__{cond}"] = np.array(bench_shas[cond])
    for part_name in ("temp_cal", "cp_cal", "id_test"):
        arrays[f"part_labels__{part_name}"] = part_labels[part_name]
        arrays[f"part_shas__{part_name}"] = np.array(part_shas[part_name])

    ckpt_hashes: dict[str, str] = {}
    parity_checks: dict[str, float] = {}

    for seed in seeds:
        ckpt_path = ckpt_dir / f"cnn_medium_s4_seed{seed}.pt"
        ckpt_hashes[ckpt_path.name] = sha256_file(ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = payload["architecture"]
        model = _build_plain_cnn(
            in_channels=arch["channels"],
            num_classes=arch["num_classes"],
            depths=arch["depths"],
            widths=arch["widths"],
            dropout=payload["dropout"],
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        mean = float(payload["mean"])
        std = float(payload["std"])

        for part_name in ("temp_cal", "cp_cal", "id_test"):
            arrays[f"logits__cnn_seed{seed}__{part_name}"] = _infer_cnn_logits(
                model, part_images[part_name], mean, std, device, batch_size=batch_size
            )

        # Load saved Shift360 probabilities for exact parity check
        saved = json.loads(
            (existing_eval_dir / "predictions" / f"cnn_seed{seed}.json").read_text(encoding="utf-8")
        )
        max_abs_diff = 0.0
        for cond in conditions:
            logits = _infer_cnn_logits(
                model, bench_images[cond], mean, std, device, batch_size=batch_size
            )
            arrays[f"logits__cnn_seed{seed}__{cond}"] = logits
            probs = softmax(logits)

            # Align saved predictions by (group, true_label)
            s_cond = saved["conditions"][cond]
            saved_map = {
                (int(g), int(y)): np.array(p, dtype=np.float64)
                for g, y, p in zip(s_cond["groups"], s_cond["true_labels"], s_cond["probabilities"])
            }
            saved_aligned = np.stack([saved_map[(int(g), int(y))] for g, y in zip(ref_g, ref_y)])
            diff = float(np.max(np.abs(probs - saved_aligned)))
            max_abs_diff = max(max_abs_diff, diff)
        parity_checks[f"cnn_seed{seed}"] = max_abs_diff

    # Radial ridge baseline
    rb_path = ckpt_dir / "radial_baseline.npz"
    ckpt_hashes[rb_path.name] = sha256_file(rb_path)
    rb_data = np.load(rb_path)
    rb = {k: rb_data[k] for k in rb_data.files}

    for part_name in ("temp_cal", "cp_cal", "id_test"):
        arrays[f"logits__radial__{part_name}"] = _infer_radial_scores(rb, part_images[part_name])

    saved_rb = json.loads(
        (existing_eval_dir / "predictions" / "radial_baseline.json").read_text(encoding="utf-8")
    )
    rb_max_diff = 0.0
    for cond in conditions:
        scores = _infer_radial_scores(rb, bench_images[cond])
        arrays[f"logits__radial__{cond}"] = scores
        s_cond = saved_rb["conditions"][cond]
        saved_map = {
            (int(g), int(y)): np.array(s, dtype=np.float64)
            for g, y, s in zip(s_cond["groups"], s_cond["true_labels"], s_cond["scores"])
        }
        saved_aligned = np.stack([saved_map[(int(g), int(y))] for g, y in zip(ref_g, ref_y)])
        rb_max_diff = max(rb_max_diff, float(np.max(np.abs(scores - saved_aligned))))
    parity_checks["radial_baseline"] = rb_max_diff

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, **arrays)

    return {
        "device": str(device),
        "logits_file": str(out_npz_path),
        "logits_sha256": sha256_file(out_npz_path),
        "checkpoint_sha256s": ckpt_hashes,
        "max_abs_parity_diff_vs_shift360": parity_checks,
    }
