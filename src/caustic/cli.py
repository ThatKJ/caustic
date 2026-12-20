"""Command-line interface for CAUSTIC."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from caustic.inference import extract_all_logits
from caustic.pipeline import load_config, run_analysis, verify_saved_results
from caustic.provenance import build_nominal_partitions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="caustic",
        description="CAUSTIC — Scientific ML reliability under observational distribution shifts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Verify disjoint partitions and extract raw logits.")
    p_ext.add_argument("--config", type=Path, required=True)
    p_ext.add_argument("--out", type=Path, default=Path("results"))

    p_run = sub.add_parser("run", help="Run calibration, conformal, selective-prediction & paired audit.")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--logits", type=Path, default=Path("results/logits/model1_logits.npz"))
    p_run.add_argument("--out", type=Path, default=Path("results"))

    p_ver = sub.add_parser("verify", help="Independently recalculate metrics from saved logits.")
    p_ver.add_argument("--logits", type=Path, default=Path("results/logits/model1_logits.npz"))
    p_ver.add_argument("--results", type=Path, default=Path("results/metrics/caustic_results.json"))

    p_fig = sub.add_parser("figures", help="Generate publication-grade diagnostic figures.")
    p_fig.add_argument("--results", type=Path, default=Path("results/metrics/caustic_results.json"))
    p_fig.add_argument("--logits", type=Path, default=Path("results/logits/model1_logits.npz"))
    p_fig.add_argument("--out", type=Path, default=Path("results/figures"))
    p_fig.add_argument(
        "--benchmark-dir",
        type=Path,
        default=None,
        help="Optional directory of raw benchmark .npy files (falls back to observatory/data/images).",
    )

    args = parser.parse_args(argv)

    if args.command == "extract":
        cfg = load_config(args.config)
        root_env = cfg["sources"].get("data_root_env", "CAUSTIC_DATA_ROOT")
        data_root = Path(os.environ[root_env]) if root_env in os.environ else None
        if data_root is not None:
            for key in ("raw_pool_dir", "train_dir", "benchmark_dir", "checkpoints_dir", "existing_eval_dir"):
                p = Path(cfg["sources"][key])
                if not p.is_absolute():
                    cfg["sources"][key] = str(data_root / p)
        bundle = build_nominal_partitions(
            raw_pool_dir=Path(cfg["sources"]["raw_pool_dir"]),
            train_dir=Path(cfg["sources"]["train_dir"]),
            benchmark_manifest_path=Path(cfg["sources"]["benchmark_dir"]) / "manifest.json",
            classes=tuple(cfg["classes"]),
            split_seed=int(cfg["experiment"]["split_seed"]),
            temp_cal_per_class=int(cfg["partitions"]["temp_cal_per_class"]),
            cp_cal_per_class=int(cfg["partitions"]["cp_cal_per_class"]),
            id_test_per_class=int(cfg["partitions"]["id_test_per_class"]),
            partition_shuffle_seed=int(cfg["partitions"]["partition_shuffle_seed"]),
        )
        man_dir = args.out / "manifests"
        man_dir.mkdir(parents=True, exist_ok=True)
        (man_dir / "partitions.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        info = extract_all_logits(cfg, bundle, args.out / "logits" / "model1_logits.npz")
        (man_dir / "extraction_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        res = run_analysis(cfg, args.logits, args.out)
        print(
            f"Completed {res['experiment']['name']}: "
            f"{len(res['conditions'])} conditions, "
            f"temperatures={ {k: round(v, 4) for k, v in res['temperatures_fitted_on_temp_cal'].items()} }"
        )
        return 0

    if args.command == "verify":
        report = verify_saved_results(args.logits, args.results)
        print(json.dumps(report, indent=2))
        return 0 if report["all_ok"] else 1

    if args.command == "figures":
        from caustic.figures import generate_all_figures

        bdir = args.benchmark_dir
        if bdir is None and "CAUSTIC_BENCHMARK_DIR" in os.environ:
            bdir = Path(os.environ["CAUSTIC_BENCHMARK_DIR"])
        paths = generate_all_figures(args.results, args.logits, args.out, bench_dir=bdir)
        for p in paths:
            print(f"wrote {p}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
