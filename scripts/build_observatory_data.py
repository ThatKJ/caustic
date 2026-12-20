"""Export compact real CAUSTIC outputs and paired lensing PNGs for the Observatory UI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "results" / "metrics" / "caustic_results.json"
PARTITIONS_JSON = ROOT / "results" / "manifests" / "partitions.json"
EXTRACT_JSON = ROOT / "results" / "manifests" / "extraction_manifest.json"
DEFAULT_BENCH_DIR = Path(os.environ.get("CAUSTIC_BENCHMARK_DIR", "data/benchmark_11cond"))
OUT_DIR = ROOT / "observatory" / "data"


def _save_cutout(arr: np.ndarray, out_path: Path, *, cmap: str, vmin: float, vmax: float) -> None:
    fig = plt.figure(figsize=(2.4, 2.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.axis("off")
    fig.savefig(out_path, dpi=100, pad_inches=0)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Observatory JSON and optional cutout PNGs.")
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCH_DIR)
    args = parser.parse_args()
    bench_dir = args.benchmark_dir

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    parts = json.loads(PARTITIONS_JSON.read_text(encoding="utf-8"))
    ext = json.loads(EXTRACT_JSON.read_text(encoding="utf-8"))

    # Export real simulated lensing cutouts if raw .npy benchmark dir is present;
    # otherwise reuse previously exported PNGs inside observatory/data/images/.
    exported_examples: dict[str, list[dict]] = {}
    for cond in res["conditions"]:
        exs = res["unanimous_5seed_errors"][cond]["examples"][:3]
        out_list = []
        for idx, ex in enumerate(exs):
            stem = f"{cond}_g{ex['group']:03d}_{ex['true_class']}_{idx}"
            nom_out = img_dir / f"{stem}_nom.png"
            shf_out = img_dir / f"{stem}_shf.png"
            diff_out = img_dir / f"{stem}_diff.png"
            nom_p = bench_dir / ex["nominal_path"]
            shf_p = bench_dir / ex["shifted_path"]
            if nom_p.exists() and shf_p.exists():
                nom = np.load(nom_p, allow_pickle=False).astype(np.float64)
                shf = np.load(shf_p, allow_pickle=False).astype(np.float64)
                diff = shf - nom
                vmin, vmax = float(np.percentile(nom, 1)), float(np.percentile(nom, 99.5))
                dmax = max(1e-6, float(np.percentile(np.abs(diff), 99.5)))
                _save_cutout(nom, nom_out, cmap="inferno", vmin=vmin, vmax=vmax)
                _save_cutout(shf, shf_out, cmap="inferno", vmin=vmin, vmax=vmax)
                _save_cutout(diff, diff_out, cmap="coolwarm", vmin=-dmax, vmax=dmax)
            if nom_out.exists() and shf_out.exists() and diff_out.exists():
                out_list.append(
                    {
                        **ex,
                        "nom_img": f"data/images/{stem}_nom.png",
                        "shf_img": f"data/images/{stem}_shf.png",
                        "diff_img": f"data/images/{stem}_diff.png",
                    }
                )
        if out_list:
            exported_examples[cond] = out_list

    ref_cutouts = []
    for cond in ("nominal", "psf_016", "bkg_002", "ring_matched"):
        name = f"ref_000_axion_{cond}.png"
        out_png = img_dir / name
        fp = bench_dir / f"000_axion_{cond}.npy"
        if fp.exists() and (bench_dir / "000_axion_nominal.npy").exists():
            arr = np.load(fp, allow_pickle=False).astype(np.float64)
            nom_ref = np.load(bench_dir / "000_axion_nominal.npy", allow_pickle=False).astype(np.float64)
            vmin, vmax = float(np.percentile(nom_ref, 1)), float(np.percentile(nom_ref, 99.5))
            _save_cutout(arr, out_png, cmap="inferno", vmin=vmin, vmax=vmax)
        if out_png.exists():
            ref_cutouts.append({"condition": cond, "img": f"data/images/{name}"})

    payload = {
        "schema_version": res["schema_version"],
        "experiment": res["experiment"],
        "generated_utc": res["generated_utc"],
        "classes": res["classes"],
        "conditions": res["conditions"],
        "condition_categories": res["condition_categories"],
        "seeds": res["seeds"],
        "conformal_alphas": res["conformal_alphas"],
        "primary_alpha": res["primary_alpha"],
        "temperatures": res["temperatures_fitted_on_temp_cal"],
        "id_test": res["id_test_exchangeable_ref"],
        "conditions_eval": res["conditions_eval"],
        "bootstrap_ci95": res["bootstrap_ci95"],
        "multiplicity_adjusted": res.get("multiplicity_adjusted", {}),
        "auroc_decomposition": res.get("auroc_decomposition", {}),
        "unanimous_5seed_errors": res["unanimous_5seed_errors"],
        "failure_examples": exported_examples,
        "ref_cutouts": ref_cutouts,
        "provenance": {
            "disjoint_check": parts["disjoint_check"],
            "train_canonical_digest": parts["train_canonical_digest"],
            "benchmark_manifest_sha256": parts["benchmark_manifest_sha256"],
            "logits_sha256": ext["logits_sha256"],
            "checkpoint_sha256s": ext["checkpoint_sha256s"],
            "parity_vs_shift360": ext["max_abs_parity_diff_vs_shift360"],
        },
        "notes": res["notes"],
    }

    (OUT_DIR / "observatory_data.json").write_text(json.dumps(payload), encoding="utf-8")
    # Wrap as global JS variable so index.html works seamlessly even over file://
    (OUT_DIR / "observatory_data.js").write_text(
        "window.CAUSTIC_DATA = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"Exported observatory data ({sum(len(v) for v in exported_examples.values())} failure triplets)")


if __name__ == "__main__":
    main()
