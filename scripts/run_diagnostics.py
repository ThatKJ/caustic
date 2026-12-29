"""Run CAUSTIC Days 2-5 extended diagnostics purely from results/logits/model1_logits.npz."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from caustic.calibration import ensemble_uncertainty_decomposition
from caustic.diagnostics import (
    class_stratified_abstention,
    conformal_alpha_sweep,
    holm_bonferroni,
    mann_whitney_decomposition,
    multi_bin_calibration_audit,
    paired_transition_summary,
    temperature_shift_sensitivity,
)
from caustic.metrics import softmax


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    data = np.load(root / "results" / "logits" / "model1_logits.npz")
    classes = ["no_sub", "cdm", "axion"]
    conditions = [
        "nominal", "noise_redraw", "mass_095", "mass_0975", "mass_1025", "mass_105",
        "ring_matched", "bkg_002", "bkg_003", "psf_012", "psf_016",
    ]

    # Exact keys from results/logits/model1_logits.npz
    temp_logits = np.stack([data[f"logits__cnn_seed{s}__temp_cal"] for s in range(5)], axis=0)
    temp_labels = data["part_labels__temp_cal"]
    cp_logits = np.stack([data[f"logits__cnn_seed{s}__cp_cal"] for s in range(5)], axis=0)
    cp_labels = data["part_labels__cp_cal"]
    id_logits = np.stack([data[f"logits__cnn_seed{s}__id_test"] for s in range(5)], axis=0)
    id_labels = data["part_labels__id_test"]
    bench_labels = data["bench_labels"]

    # Ensemble average logits & probabilities
    cp_probs_ens = softmax(cp_logits, 1.0).mean(axis=0)
    id_probs_ens = softmax(id_logits, 1.0).mean(axis=0)

    eval_logits: dict[str, tuple[np.ndarray, np.ndarray]] = {"id_test": (id_logits.mean(axis=0), id_labels)}
    eval_probs: dict[str, tuple[np.ndarray, np.ndarray]] = {"id_test": (id_probs_ens, id_labels)}
    mi_decomp: dict[str, dict] = {}
    paired_trans: dict[str, dict] = {}
    multibin: dict[str, dict] = {"id_test": multi_bin_calibration_audit(id_probs_ens, id_labels)}

    nom_logits = np.stack([data[f"logits__cnn_seed{s}__nominal"] for s in range(5)], axis=0)
    nom_probs = softmax(nom_logits, 1.0).mean(axis=0)

    for c in conditions:
        l_arr = np.stack([data[f"logits__cnn_seed{s}__{c}"] for s in range(5)], axis=0)
        y_arr = bench_labels
        p_seeds = softmax(l_arr, 1.0)
        p_ens = p_seeds.mean(axis=0)
        eval_logits[c] = (l_arr.mean(axis=0), y_arr)
        eval_probs[c] = (p_ens, y_arr)
        multibin[c] = multi_bin_calibration_audit(p_ens, y_arr)
        dec = ensemble_uncertainty_decomposition(p_seeds)
        is_err = (np.argmax(p_ens, axis=1) != y_arr).astype(np.int64)
        mi_decomp[c] = mann_whitney_decomposition(is_err, dec["mutual_information"], y_arr)
        if c != "nominal":
            paired_trans[c] = paired_transition_summary(nom_probs, p_ens, y_arr)

    # Temperature shift sensitivity for post-ensemble & each individual seed
    temp_sens = {
        "ensemble_raw_logit_avg": temperature_shift_sensitivity(
            temp_logits.mean(axis=0), temp_labels, eval_logits
        ),
        "radial_baseline": temperature_shift_sensitivity(
            data["logits__radial__temp_cal"],
            temp_labels,
            {
                "id_test": (data["logits__radial__id_test"], id_labels),
                **{c: (data[f"logits__radial__{c}"], bench_labels) for c in conditions},
            },
        ),
        "per_seed": {},
    }
    for s in range(5):
        s_eval = {"id_test": (id_logits[s], id_labels)}
        for c in conditions:
            s_eval[c] = (data[f"logits__cnn_seed{s}__{c}"], bench_labels)
        temp_sens["per_seed"][f"seed{s}"] = temperature_shift_sensitivity(
            temp_logits[s], temp_labels, s_eval
        )

    # Conformal alpha sweep (incl. randomized APS)
    cp_sweep = conformal_alpha_sweep(cp_probs_ens, cp_labels, eval_probs, alphas=(0.05, 0.10, 0.20), randomize_seed=0)

    # Class-stratified abstention at cp_cal 90%-acceptance MSP uncertainty threshold
    cp_unc = 1.0 - cp_probs_ens.max(axis=1)
    thr_90 = float(np.quantile(cp_unc, 0.90))
    abstention = {
        c: class_stratified_abstention(p, y, 1.0 - p.max(axis=1), threshold=thr_90, class_names=classes)
        for c, (p, y) in eval_probs.items()
    }

    out = {
        "multi_bin_calibration": multibin,
        "temperature_shift_sensitivity": temp_sens,
        "conformal_alpha_sweep": cp_sweep,
        "epistemic_mi_simpsons_decomposition": mi_decomp,
        "paired_transitions": paired_trans,
        "class_stratified_abstention_at_cp_q90": abstention,
    }
    dest = root / "results" / "metrics" / "caustic_diagnostics_v1.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {dest} ({dest.stat().st_size} bytes)")
    print("psf_016 MI decomp:", mi_decomp["psf_016"])
    print("mass_095 MI decomp:", mi_decomp["mass_095"])
    print("noise_redraw paired:", paired_trans["noise_redraw"])


if __name__ == "__main__":
    main()
