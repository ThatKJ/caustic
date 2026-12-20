"""End-to-end deterministic CAUSTIC experiment pipeline and independent verification."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from caustic.calibration import (
    ensemble_uncertainty_decomposition,
    fit_temperature_scaling,
    probs_to_centered_logits,
    uncertainty_scores_single,
)
from caustic.conformal import evaluate_conformal_sets, fit_split_conformal, predict_conformal_sets
from caustic.metrics import (
    binary_auroc,
    brier_score,
    classwise_ece,
    decompose_auroc_within_vs_cross,
    expected_calibration_error,
    high_confidence_errors,
    macro_f1,
    macro_ovr_auroc,
    nll_score,
    paired_transition_profile,
    risk_coverage_curve,
    selective_abstention_by_class,
    softmax,
)
from caustic.provenance import sha256_file
from caustic.stats import (
    holm_bonferroni_adjust,
    paired_group_bootstrap,
    student_t_interval_95,
    wilson_interval_95,
)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _eval_prob_block(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int,
    ece_bins: int,
    hc_thresholds: tuple[float, ...],
) -> dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    acc = float(np.mean(pred == y_true))
    mf1, pc_f1 = macro_f1(y_true, pred, num_classes)
    recalls = [
        float(np.mean(pred[y_true == c] == c)) if int(np.sum(y_true == c)) > 0 else None
        for c in range(num_classes)
    ]
    pred_share = [float(np.mean(pred == c)) for c in range(num_classes)]
    ece_eq = expected_calibration_error(probs, y_true, n_bins=ece_bins, adaptive=False)
    ece_ad = expected_calibration_error(probs, y_true, n_bins=ece_bins, adaptive=True)
    cw_ece = classwise_ece(probs, y_true, n_bins=ece_bins)
    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": mf1,
        "per_class_f1": pc_f1,
        "macro_auc": macro_ovr_auroc(probs, y_true),
        "per_class_recall": recalls,
        "predicted_class_share": pred_share,
        "nll": nll_score(probs, y_true),
        "brier": brier_score(probs, y_true),
        "ece": ece_eq["ece"],
        "ada_ece": ece_ad["ece"],
        "mce": ece_eq["mce"],
        "cw_ece": cw_ece["mean_cw_ece"],
        "per_class_cw_ece": cw_ece["per_class_cw_ece"],
        "mean_confidence": ece_eq["mean_confidence"],
        "signed_confidence_gap": ece_eq["signed_confidence_gap"],
        "reliability_bins": ece_eq["bins"],
        "high_confidence_errors": high_confidence_errors(probs, y_true, thresholds=hc_thresholds),
    }


def _compact_rc(rc: dict[str, Any]) -> dict[str, Any]:
    """Keep sampled curve points alongside exact AURC/E-AURC/AUROC for clean JSON."""
    covs = rc["curve_coverages"]
    risks = rc["curve_risks"]
    n = len(covs)
    idxs = sorted(set([0, n - 1] + np.linspace(0, n - 1, min(60, n)).astype(int).tolist()))
    return {
        "n": rc["n"],
        "base_risk": rc["base_risk"],
        "aurc": rc["aurc"],
        "oracle_aurc": rc["oracle_aurc"],
        "e_aurc": rc["e_aurc"],
        "failure_auroc": rc["failure_auroc"],
        "risk_at_coverage": rc["risk_at_coverage"],
        "curve_coverages": [covs[i] for i in idxs],
        "curve_risks": [risks[i] for i in idxs],
    }


def _summarize_uncertainty_methods(
    probs: np.ndarray,
    unc_map: dict[str, np.ndarray],
    y_true: np.ndarray,
    id_thresholds: dict[str, float],
    *,
    matched_coverages: tuple[float, ...],
    num_classes: int,
) -> dict[str, Any]:
    correct = (np.argmax(probs, axis=1) == y_true).astype(np.float64)
    out: dict[str, Any] = {}
    for name, unc in unc_map.items():
        rc = risk_coverage_curve(correct, unc, matched_coverages=matched_coverages)
        item = _compact_rc(rc)
        if name in id_thresholds:
            item["id_threshold_abstention"] = selective_abstention_by_class(
                probs, unc, y_true, id_thresholds[name], num_classes
            )
        out[name] = item
    return out


def _fit_id_selective_threshold(unc_cal: np.ndarray, target_coverage: float = 0.80) -> float:
    """Choose uncertainty threshold strictly on ``cp_cal`` to achieve target nominal coverage."""
    return float(np.quantile(unc_cal, target_coverage, method="higher"))


def run_analysis(cfg: dict[str, Any], logits_path: Path, out_dir: Path) -> dict[str, Any]:
    """Run complete calibration, conformal, selective-prediction, and paired reliability audit."""
    data = np.load(logits_path, allow_pickle=False)
    classes = tuple(cfg["classes"])
    num_classes = len(classes)
    conditions = tuple(cfg["conditions"])
    seeds = list(cfg["sources"]["seeds"])
    cal_cfg = cfg["calibration"]
    ece_bins = int(cal_cfg["ece_bins"])
    t_lo, t_hi = map(float, cal_cfg["temperature_bounds"])
    alphas = [float(a) for a in cal_cfg["conformal_alphas"]]
    primary_alpha = float(cal_cfg["primary_alpha"])
    matched_covs = tuple(float(c) for c in cal_cfg["selective_coverages"])
    hc_thrs = tuple(float(t) for t in cal_cfg["high_confidence_error_thresholds"])
    n_boot = int(cfg["experiment"]["bootstrap_replicates"])
    boot_seed = int(cfg["experiment"]["bootstrap_seed"])

    bench_groups = data["bench_groups"]
    bench_labels = data["bench_labels"]
    y_temp = data["part_labels__temp_cal"]
    y_cp = data["part_labels__cp_cal"]
    y_id = data["part_labels__id_test"]

    # 1. Fit scalar temperature scaling strictly on temp_cal (400/class, zero overlap with train/cp/eval)
    temperatures: dict[str, float] = {}
    for seed in seeds:
        z_t = data[f"logits__cnn_seed{seed}__temp_cal"]
        temperatures[f"cnn_seed{seed}"] = fit_temperature_scaling(
            z_t, y_temp, t_min=t_lo, t_max=t_hi
        )
    temperatures["radial"] = fit_temperature_scaling(
        data["logits__radial__temp_cal"], y_temp, t_min=t_lo, t_max=t_hi
    )

    # Ensemble mean temperature-scaled & raw probabilities on temp_cal / cp_cal / id_test
    def _ens_probs(split_key: str, *, calibrated: bool) -> np.ndarray:
        member = np.stack(
            [
                softmax(
                    data[f"logits__cnn_seed{s}__{split_key}"],
                    temperature=temperatures[f"cnn_seed{s}"] if calibrated else 1.0,
                )
                for s in seeds
            ],
            axis=0,
        )
        return member  # (M, N, K)

    # Fit post-ensemble scalar temperature T_ens strictly on temp_cal mean probabilities
    ens_temp_cal_mean = np.mean(_ens_probs("temp_cal", calibrated=True), axis=0)
    t_ens = fit_temperature_scaling(
        probs_to_centered_logits(ens_temp_cal_mean), y_temp, t_min=t_lo, t_max=t_hi
    )
    temperatures["ensemble_post_ts"] = t_ens

    def _ens_post_ts_probs(split_key: str) -> np.ndarray:
        mean_p = np.mean(_ens_probs(split_key, calibrated=True), axis=0)
        return softmax(probs_to_centered_logits(mean_p), temperature=t_ens)

    # 2. Fit conformal calibrators (LAC, APS, Mondrian LAC) & selective thresholds strictly on cp_cal
    conformal_models: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    id_sel_thresholds: dict[str, dict[str, float]] = {}

    def _fit_all_cp_for_model(model_key: str, cal_probs: np.ndarray) -> None:
        conformal_models[model_key] = {}
        for alpha in alphas:
            akey = f"{alpha:.2f}"
            conformal_models[model_key][akey] = {
                "lac": fit_split_conformal(cal_probs, y_cp, alpha=alpha, method="lac"),
                "aps": fit_split_conformal(
                    cal_probs, y_cp, alpha=alpha, method="aps", randomize=False
                ),
                "mondrian_lac": fit_split_conformal(
                    cal_probs, y_cp, alpha=alpha, method="mondrian_lac"
                ),
            }

    for seed in seeds:
        m_raw = f"cnn_seed{seed}_raw"
        m_ts = f"cnn_seed{seed}_ts"
        p_cp_raw = softmax(data[f"logits__cnn_seed{seed}__cp_cal"], 1.0)
        p_cp_ts = softmax(data[f"logits__cnn_seed{seed}__cp_cal"], temperatures[f"cnn_seed{seed}"])
        _fit_all_cp_for_model(m_raw, p_cp_raw)
        _fit_all_cp_for_model(m_ts, p_cp_ts)
        u_raw = uncertainty_scores_single(p_cp_raw)
        u_ts = uncertainty_scores_single(p_cp_ts)
        id_sel_thresholds[m_raw] = {k: _fit_id_selective_threshold(v, 0.80) for k, v in u_raw.items()}
        id_sel_thresholds[m_ts] = {k: _fit_id_selective_threshold(v, 0.80) for k, v in u_ts.items()}

    # Radial baseline
    p_cp_rb_raw = softmax(data["logits__radial__cp_cal"], 1.0)
    p_cp_rb_ts = softmax(data["logits__radial__cp_cal"], temperatures["radial"])
    _fit_all_cp_for_model("radial_raw", p_cp_rb_raw)
    _fit_all_cp_for_model("radial_ts", p_cp_rb_ts)
    id_sel_thresholds["radial_raw"] = {
        k: _fit_id_selective_threshold(v, 0.80)
        for k, v in uncertainty_scores_single(p_cp_rb_raw).items()
    }
    id_sel_thresholds["radial_ts"] = {
        k: _fit_id_selective_threshold(v, 0.80)
        for k, v in uncertainty_scores_single(p_cp_rb_ts).items()
    }

    # 5-seed Deep Ensemble (raw, member-TS, and post-ensemble TS)
    ens_cp_raw = ensemble_uncertainty_decomposition(_ens_probs("cp_cal", calibrated=False))
    ens_cp_ts = ensemble_uncertainty_decomposition(_ens_probs("cp_cal", calibrated=True))
    ens_cp_post = _ens_post_ts_probs("cp_cal")
    _fit_all_cp_for_model("ensemble_raw", ens_cp_raw["mean_probs"])
    _fit_all_cp_for_model("ensemble_ts", ens_cp_ts["mean_probs"])
    _fit_all_cp_for_model("ensemble_post_ts", ens_cp_post)
    for ekey, edec in (("ensemble_raw", ens_cp_raw), ("ensemble_ts", ens_cp_ts)):
        id_sel_thresholds[ekey] = {
            k: _fit_id_selective_threshold(edec[k], 0.80)
            for k in ("msp_uncertainty", "margin_uncertainty", "total_entropy", "mutual_information", "vote_disagreement", "probability_variance")
        }
    id_sel_thresholds["ensemble_post_ts"] = {
        k: _fit_id_selective_threshold(v, 0.80)
        for k, v in uncertainty_scores_single(ens_cp_post).items()
    }

    # 3. Evaluate helper across any split key
    def _evaluate_split(split_key: str, y_true: np.ndarray, *, nom_member_raw=None, nom_member_ts=None, nom_rb_raw=None, nom_rb_ts=None) -> dict[str, Any]:
        out: dict[str, Any] = {"seeds_raw": {}, "seeds_ts": {}, "conformal": {}}
        member_raw = _ens_probs(split_key, calibrated=False)
        member_ts = _ens_probs(split_key, calibrated=True)
        rb_raw = softmax(data[f"logits__radial__{split_key}"], 1.0)
        rb_ts = softmax(data[f"logits__radial__{split_key}"], temperatures["radial"])

        for idx, seed in enumerate(seeds):
            pr = member_raw[idx]
            pt = member_ts[idx]
            mr = _eval_prob_block(pr, y_true, num_classes=num_classes, ece_bins=ece_bins, hc_thresholds=hc_thrs)
            mt = _eval_prob_block(pt, y_true, num_classes=num_classes, ece_bins=ece_bins, hc_thresholds=hc_thrs)
            # Invariance check: scalar temperature scaling MUST NOT alter argmax accuracy
            assert abs(mr["accuracy"] - mt["accuracy"]) < 1e-12, "Temp scaling altered argmax!"
            mr["selective"] = _summarize_uncertainty_methods(
                pr, uncertainty_scores_single(pr), y_true, id_sel_thresholds[f"cnn_seed{seed}_raw"],
                matched_coverages=matched_covs, num_classes=num_classes,
            )
            mt["selective"] = _summarize_uncertainty_methods(
                pt, uncertainty_scores_single(pt), y_true, id_sel_thresholds[f"cnn_seed{seed}_ts"],
                matched_coverages=matched_covs, num_classes=num_classes,
            )
            if nom_member_raw is not None:
                mr["paired_transition"] = paired_transition_profile(
                    nom_member_raw[idx], pr, y_true, num_classes=num_classes, high_conf_thr=0.80
                )
                mt["paired_transition"] = paired_transition_profile(
                    nom_member_ts[idx], pt, y_true, num_classes=num_classes, high_conf_thr=0.80
                )
            out["seeds_raw"][str(seed)] = mr
            out["seeds_ts"][str(seed)] = mt

        # Radial baseline
        rb_r_eval = _eval_prob_block(rb_raw, y_true, num_classes=num_classes, ece_bins=ece_bins, hc_thresholds=hc_thrs)
        rb_t_eval = _eval_prob_block(rb_ts, y_true, num_classes=num_classes, ece_bins=ece_bins, hc_thresholds=hc_thrs)
        rb_r_eval["selective"] = _summarize_uncertainty_methods(
            rb_raw, uncertainty_scores_single(rb_raw), y_true, id_sel_thresholds["radial_raw"],
            matched_coverages=matched_covs, num_classes=num_classes,
        )
        rb_t_eval["selective"] = _summarize_uncertainty_methods(
            rb_ts, uncertainty_scores_single(rb_ts), y_true, id_sel_thresholds["radial_ts"],
            matched_coverages=matched_covs, num_classes=num_classes,
        )
        if nom_rb_raw is not None:
            rb_r_eval["paired_transition"] = paired_transition_profile(
                nom_rb_raw, rb_raw, y_true, num_classes=num_classes, high_conf_thr=0.80
            )
            rb_t_eval["paired_transition"] = paired_transition_profile(
                nom_rb_ts, rb_ts, y_true, num_classes=num_classes, high_conf_thr=0.80
            )
        out["radial_raw"] = rb_r_eval
        out["radial_ts"] = rb_t_eval

        # Ensemble raw & temperature-scaled
        for ekey, mem in (("ensemble_raw", member_raw), ("ensemble_ts", member_ts)):
            edec = ensemble_uncertainty_decomposition(mem)
            eeval = _eval_prob_block(
                edec["mean_probs"], y_true, num_classes=num_classes, ece_bins=ece_bins, hc_thresholds=hc_thrs
            )
            unc_map = {
                "msp_uncertainty": edec["msp_uncertainty"],
                "margin_uncertainty": edec["margin_uncertainty"],
                "total_entropy": edec["total_entropy"],
                "expected_entropy": edec["expected_entropy"],
                "mutual_information": edec["mutual_information"],
                "vote_disagreement": edec["vote_disagreement"],
                "probability_variance": edec["probability_variance"],
            }
            eeval["mean_expected_entropy"] = float(np.mean(edec["expected_entropy"]))
            eeval["mean_mutual_information"] = float(np.mean(edec["mutual_information"]))
            eeval["mean_vote_disagreement"] = float(np.mean(edec["vote_disagreement"]))
            eeval["selective"] = _summarize_uncertainty_methods(
                edec["mean_probs"], unc_map, y_true, id_sel_thresholds[ekey],
                matched_coverages=matched_covs, num_classes=num_classes,
            )
            if nom_member_raw is not None:
                nom_m = nom_member_raw if ekey == "ensemble_raw" else nom_member_ts
                nom_edec = ensemble_uncertainty_decomposition(nom_m)
                eeval["paired_transition"] = paired_transition_profile(
                    nom_edec["mean_probs"], edec["mean_probs"], y_true, num_classes=num_classes, high_conf_thr=0.80
                )
            out[ekey] = eeval

        # Post-ensemble temperature-scaled ablation (T_ens fitted strictly on temp_cal)
        ens_post_p = _ens_post_ts_probs(split_key)
        ep_eval = _eval_prob_block(
            ens_post_p, y_true, num_classes=num_classes, ece_bins=ece_bins, hc_thresholds=hc_thrs
        )
        ep_eval["selective"] = _summarize_uncertainty_methods(
            ens_post_p, uncertainty_scores_single(ens_post_p), y_true, id_sel_thresholds["ensemble_post_ts"],
            matched_coverages=matched_covs, num_classes=num_classes,
        )
        if nom_member_ts is not None:
            nom_post_p = softmax(probs_to_centered_logits(np.mean(nom_member_ts, axis=0)), temperature=t_ens)
            ep_eval["paired_transition"] = paired_transition_profile(
                nom_post_p, ens_post_p, y_true, num_classes=num_classes, high_conf_thr=0.80
            )
        out["ensemble_post_ts"] = ep_eval

        # Conformal evaluation for ensemble_ts, ensemble_raw, ensemble_post_ts, radial_ts, radial_raw, and 5-seed mean
        def _eval_cp(mkey: str, probs: np.ndarray) -> dict[str, Any]:
            res: dict[str, Any] = {}
            for alpha in alphas:
                akey = f"{alpha:.2f}"
                res[akey] = {}
                for method in ("lac", "aps", "mondrian_lac"):
                    psets = predict_conformal_sets(conformal_models[mkey][akey][method], probs)
                    res[akey][method] = evaluate_conformal_sets(psets, y_true, target_coverage=1.0 - alpha)
            return res

        ens_raw_p = np.mean(member_raw, axis=0)
        ens_ts_p = np.mean(member_ts, axis=0)
        out["conformal"]["ensemble_raw"] = _eval_cp("ensemble_raw", ens_raw_p)
        out["conformal"]["ensemble_ts"] = _eval_cp("ensemble_ts", ens_ts_p)
        out["conformal"]["ensemble_post_ts"] = _eval_cp("ensemble_post_ts", ens_post_p)
        out["conformal"]["radial_raw"] = _eval_cp("radial_raw", rb_raw)
        out["conformal"]["radial_ts"] = _eval_cp("radial_ts", rb_ts)
        for idx, seed in enumerate(seeds):
            out["conformal"][f"cnn_seed{seed}_raw"] = _eval_cp(f"cnn_seed{seed}_raw", member_raw[idx])
            out["conformal"][f"cnn_seed{seed}_ts"] = _eval_cp(f"cnn_seed{seed}_ts", member_ts[idx])

        # Seed-level aggregated summaries (separating training-seed variance!)
        agg: dict[str, Any] = {}
        for mode in ("raw", "ts"):
            sdict = out[f"seeds_{mode}"]
            agg[mode] = {
                "accuracy": student_t_interval_95([sdict[str(s)]["accuracy"] for s in seeds]),
                "ece": student_t_interval_95([sdict[str(s)]["ece"] for s in seeds]),
                "ada_ece": student_t_interval_95([sdict[str(s)]["ada_ece"] for s in seeds]),
                "nll": student_t_interval_95([sdict[str(s)]["nll"] for s in seeds]),
                "brier": student_t_interval_95([sdict[str(s)]["brier"] for s in seeds]),
                "msp_aurc": student_t_interval_95([sdict[str(s)]["selective"]["msp_uncertainty"]["aurc"] for s in seeds]),
                "msp_fail_auroc": student_t_interval_95([sdict[str(s)]["selective"]["msp_uncertainty"]["failure_auroc"] for s in seeds]),
                "hc_err_80": student_t_interval_95([sdict[str(s)]["high_confidence_errors"]["0.80"]["fraction_of_all"] for s in seeds]),
            }
            pkey = f"{primary_alpha:.2f}"
            for method in ("lac", "aps", "mondrian_lac"):
                agg[mode][f"cp_{method}_coverage"] = student_t_interval_95(
                    [out["conformal"][f"cnn_seed{s}_{mode}"][pkey][method]["empirical_coverage"] for s in seeds]
                )
                agg[mode][f"cp_{method}_set_size"] = student_t_interval_95(
                    [out["conformal"][f"cnn_seed{s}_{mode}"][pkey][method]["avg_set_size"] for s in seeds]
                )
            if nom_member_raw is not None:
                agg[mode]["flip_rate"] = student_t_interval_95(
                    [sdict[str(s)]["paired_transition"]["flip_rate"] for s in seeds]
                )
                agg[mode]["asymmetry_index"] = student_t_interval_95(
                    [sdict[str(s)]["paired_transition"]["asymmetry_index"] for s in seeds]
                )
                agg[mode]["persistent_hc_errors"] = student_t_interval_95(
                    [sdict[str(s)]["paired_transition"]["persistent_high_conf_errors"] for s in seeds]
                )
                agg[mode]["induced_hc_errors"] = student_t_interval_95(
                    [sdict[str(s)]["paired_transition"]["induced_high_conf_errors"] for s in seeds]
                )
        out["seed_summary"] = agg
        return out

    # Evaluate ID test reference (1,200 unseen exchangeable nominal images)
    id_test_res = _evaluate_split("id_test", y_id)

    # Evaluate all 11 paired benchmark conditions
    nom_raw = _ens_probs("nominal", calibrated=False)
    nom_ts = _ens_probs("nominal", calibrated=True)
    nom_rb_raw = softmax(data["logits__radial__nominal"], 1.0)
    nom_rb_ts = softmax(data["logits__radial__nominal"], temperatures["radial"])

    cond_results: dict[str, Any] = {}
    bootstrap_summary: dict[str, Any] = {}
    auroc_decompositions: dict[str, Any] = {}
    wilson_conformal: dict[str, Any] = {}
    pkey = f"{primary_alpha:.2f}"

    # Wilson 95% CIs on exchangeable ID test (n=1,200 total, n=400 per class)
    id_cp_lac = id_test_res["conformal"]["ensemble_ts"][pkey]["lac"]
    id_n_cls = len(y_id) // num_classes
    wilson_conformal["id_test"] = {
        "marginal_lac90": wilson_interval_95(round(id_cp_lac["empirical_coverage"] * len(y_id)), len(y_id)),
        "per_class_lac90": [
            wilson_interval_95(round(c * id_n_cls), id_n_cls) for c in id_cp_lac["per_class_coverage"]
        ],
    }

    for cond in conditions:
        cond_results[cond] = _evaluate_split(
            cond,
            bench_labels,
            nom_member_raw=nom_raw,
            nom_member_ts=nom_ts,
            nom_rb_raw=nom_rb_raw,
            nom_rb_ts=nom_rb_ts,
        )

        # Group-aware paired cluster bootstrap for key headline quantities (holding trained models fixed!)
        c_ts = _ens_probs(cond, calibrated=True)
        c_raw = _ens_probs(cond, calibrated=False)
        ens_ts_p = np.mean(c_ts, axis=0)
        ens_raw_p = np.mean(c_raw, axis=0)
        nom_ens_ts_p = np.mean(nom_ts, axis=0)

        # Exact Mann-Whitney within-class vs cross-class decomposition + within-class bootstrap CIs
        ed_ts = ensemble_uncertainty_decomposition(c_ts)
        err_ens_ts = (np.argmax(ed_ts["mean_probs"], axis=1) != bench_labels).astype(np.int64)
        mi_vec = ed_ts["mutual_information"]
        msp_vec = ed_ts["msp_uncertainty"]
        exph_vec = ed_ts["expected_entropy"]

        mi_dec = decompose_auroc_within_vs_cross(bench_labels, err_ens_ts, mi_vec, num_classes=num_classes)
        msp_dec = decompose_auroc_within_vs_cross(bench_labels, err_ens_ts, msp_vec, num_classes=num_classes)
        exph_dec = decompose_auroc_within_vs_cross(bench_labels, err_ens_ts, exph_vec, num_classes=num_classes)
        assert (mi_dec["reconstruction_error"] or 0.0) < 1e-12, "MI AUROC decomposition mismatch"

        # Bootstrap CI for within-class pooled MI/MSP AUROC + each estimable class
        def _within_pooled_stat(scores: np.ndarray):
            def _fn(idx: np.ndarray) -> float:
                res_d = decompose_auroc_within_vs_cross(
                    bench_labels[idx], err_ens_ts[idx], scores[idx], num_classes=num_classes
                )
                return float("nan") if res_d["within_auroc"] is None else float(res_d["within_auroc"])
            return _fn

        def _cross_pooled_stat(scores: np.ndarray):
            def _fn(idx: np.ndarray) -> float:
                res_d = decompose_auroc_within_vs_cross(
                    bench_labels[idx], err_ens_ts[idx], scores[idx], num_classes=num_classes
                )
                return float("nan") if res_d["cross_auroc"] is None else float(res_d["cross_auroc"])
            return _fn

        mi_within_ci = (
            paired_group_bootstrap(
                bench_groups, _within_pooled_stat(mi_vec), n_boot=n_boot, seed=boot_seed, null_value=0.50
            )
            if mi_dec["within_auroc"] is not None
            else None
        )
        mi_cross_ci = (
            paired_group_bootstrap(
                bench_groups, _cross_pooled_stat(mi_vec), n_boot=n_boot, seed=boot_seed, null_value=0.50
            )
            if mi_dec["cross_auroc"] is not None
            else None
        )
        per_class_mi_ci = {}
        for ci, cn in enumerate(classes):
            mc = bench_labels == ci
            n_ec = int(np.sum(err_ens_ts[mc] == 1))
            n_cc = int(np.sum(err_ens_ts[mc] == 0))
            if n_ec >= 2 and n_cc >= 2:
                def _cls_fn(idx: np.ndarray, cls_i=ci) -> float:
                    m = bench_labels[idx] == cls_i
                    v = binary_auroc(err_ens_ts[idx][m], mi_vec[idx][m])
                    return float("nan") if v is None else v
                per_class_mi_ci[cn] = paired_group_bootstrap(
                    bench_groups, _cls_fn, n_boot=n_boot, seed=boot_seed, null_value=0.50
                )
            else:
                per_class_mi_ci[cn] = None

        auroc_decompositions[cond] = {
            "mutual_information": mi_dec,
            "msp_uncertainty": msp_dec,
            "expected_entropy": exph_dec,
            "mi_within_ci95": mi_within_ci,
            "mi_cross_ci95": mi_cross_ci,
            "mi_per_class_ci95": per_class_mi_ci,
        }

        # Exact Wilson 95% CIs on benchmark marginal & per-class LAC@90 coverage
        c_lac = cond_results[cond]["conformal"]["ensemble_ts"][pkey]["lac"]
        n_cls_b = int(len(bench_labels) // num_classes)
        wilson_conformal[cond] = {
            "marginal_lac90": wilson_interval_95(
                round(c_lac["empirical_coverage"] * len(bench_labels)), len(bench_labels)
            ),
            "per_class_lac90": [
                wilson_interval_95(round(cov * n_cls_b), n_cls_b) for cov in c_lac["per_class_coverage"]
            ],
        }

        # Paired accuracy delta (ensemble_ts shifted - nominal)
        corr_c_ens = (np.argmax(ens_ts_p, axis=1) == bench_labels).astype(np.float64)
        corr_n_ens = (np.argmax(nom_ens_ts_p, axis=1) == bench_labels).astype(np.float64)

        # Conformal coverage CI (ensemble_ts LAC & APS @ primary_alpha)
        lac_sets = predict_conformal_sets(conformal_models["ensemble_ts"][pkey]["lac"], ens_ts_p)
        lac_cov = lac_sets[np.arange(len(bench_labels)), bench_labels].astype(np.float64)
        aps_sets = predict_conformal_sets(conformal_models["ensemble_ts"][pkey]["aps"], ens_ts_p)
        aps_cov = aps_sets[np.arange(len(bench_labels)), bench_labels].astype(np.float64)
        # 5-seed mean LAC coverage
        seed_lac_covs = np.stack(
            [
                predict_conformal_sets(conformal_models[f"cnn_seed{s}_ts"][pkey]["lac"], c_ts[i])[
                    np.arange(len(bench_labels)), bench_labels
                ].astype(np.float64)
                for i, s in enumerate(seeds)
            ],
            axis=0,
        )
        mean_seed_lac = np.mean(seed_lac_covs, axis=0)

        # 5-seed mean accuracy & delta vs nominal
        mean_seed_acc = np.mean(
            np.stack([(np.argmax(c_raw[i], axis=1) == bench_labels).astype(np.float64) for i in range(len(seeds))]),
            axis=0,
        )
        mean_seed_nom = np.mean(
            np.stack([(np.argmax(nom_raw[i], axis=1) == bench_labels).astype(np.float64) for i in range(len(seeds))]),
            axis=0,
        )

        # Ensemble raw ECE bootstrap
        def _ece_stat(idx: np.ndarray, pp=ens_raw_p) -> float:
            return expected_calibration_error(pp[idx], bench_labels[idx], n_bins=ece_bins)["ece"]

        def _ece_ts_stat(idx: np.ndarray, pp=ens_ts_p) -> float:
            return expected_calibration_error(pp[idx], bench_labels[idx], n_bins=ece_bins)["ece"]

        def _aurc_stat(idx: np.ndarray, pp=ens_ts_p) -> float:
            corr = (np.argmax(pp[idx], axis=1) == bench_labels[idx]).astype(np.float64)
            unc = 1.0 - np.max(pp[idx], axis=1)
            return risk_coverage_curve(corr, unc, matched_coverages=(0.8,))["aurc"]

        def _auroc_mi(idx: np.ndarray, e=err_ens_ts, s=mi_vec) -> float:
            v = binary_auroc(e[idx], s[idx])
            return float("nan") if v is None else v

        def _auroc_msp(idx: np.ndarray, e=err_ens_ts, s=msp_vec) -> float:
            v = binary_auroc(e[idx], s[idx])
            return float("nan") if v is None else v

        def _auroc_diff(idx: np.ndarray, e=err_ens_ts, s1=mi_vec, s2=msp_vec) -> float:
            v1, v2 = binary_auroc(e[idx], s1[idx]), binary_auroc(e[idx], s2[idx])
            return float("nan") if (v1 is None or v2 is None) else (v1 - v2)

        bootstrap_summary[cond] = {
            "cnn_mean_acc": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(mean_seed_acc[i])), n_boot=n_boot, seed=boot_seed),
            "cnn_mean_delta_acc": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(mean_seed_acc[i] - mean_seed_nom[i])), n_boot=n_boot, seed=boot_seed, null_value=0.0),
            "ensemble_acc": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(corr_c_ens[i])), n_boot=n_boot, seed=boot_seed),
            "ensemble_delta_acc": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(corr_c_ens[i] - corr_n_ens[i])), n_boot=n_boot, seed=boot_seed, null_value=0.0),
            "ensemble_ts_lac_cov": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(lac_cov[i])), n_boot=n_boot, seed=boot_seed, null_value=1.0 - primary_alpha),
            "ensemble_ts_aps_cov": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(aps_cov[i])), n_boot=n_boot, seed=boot_seed, null_value=1.0 - primary_alpha),
            "cnn_mean_ts_lac_cov": paired_group_bootstrap(bench_groups, lambda i: float(np.mean(mean_seed_lac[i])), n_boot=n_boot, seed=boot_seed),
            "ensemble_raw_ece": paired_group_bootstrap(bench_groups, _ece_stat, n_boot=n_boot, seed=boot_seed),
            "ensemble_ts_ece": paired_group_bootstrap(bench_groups, _ece_ts_stat, n_boot=n_boot, seed=boot_seed),
            "ensemble_ts_msp_aurc": paired_group_bootstrap(bench_groups, _aurc_stat, n_boot=n_boot, seed=boot_seed),
            "ensemble_ts_mi_fail_auroc": paired_group_bootstrap(bench_groups, _auroc_mi, n_boot=n_boot, seed=boot_seed, null_value=0.50),
            "ensemble_ts_msp_fail_auroc": paired_group_bootstrap(bench_groups, _auroc_msp, n_boot=n_boot, seed=boot_seed, null_value=0.50),
            "ensemble_ts_mi_minus_msp_auroc": paired_group_bootstrap(bench_groups, _auroc_diff, n_boot=n_boot, seed=boot_seed, null_value=0.0),
        }

    # Holm-Bonferroni multiplicity adjustment across shift conditions
    shifted_conds = [c for c in conditions if c != "nominal"]
    holm_mi_minus_msp = holm_bonferroni_adjust(
        {c: bootstrap_summary[c]["ensemble_ts_mi_minus_msp_auroc"]["p_raw_two_sided"] for c in conditions}
    )
    holm_mi_vs_half = holm_bonferroni_adjust(
        {c: bootstrap_summary[c]["ensemble_ts_mi_fail_auroc"]["p_raw_two_sided"] for c in conditions}
    )
    holm_ens_delta_acc = holm_bonferroni_adjust(
        {c: bootstrap_summary[c]["ensemble_delta_acc"]["p_raw_two_sided"] for c in shifted_conds}
    )
    holm_lac_vs_target = holm_bonferroni_adjust(
        {c: bootstrap_summary[c]["ensemble_ts_lac_cov"]["p_raw_two_sided"] for c in shifted_conds}
    )
    multiplicity_adjusted = {
        "method": "holm_bonferroni",
        "mi_minus_msp_m11": holm_mi_minus_msp,
        "mi_vs_050_m11": holm_mi_vs_half,
        "ensemble_delta_acc_m10": holm_ens_delta_acc,
        "ensemble_lac_vs_090_m10": holm_lac_vs_target,
    }

    # 4. Persistent unanimous confident errors across ALL 5 CNN seeds!
    unanimous_errors: dict[str, Any] = {}
    for cond in conditions:
        c_raw = _ens_probs(cond, calibrated=False)
        preds = np.stack([np.argmax(c_raw[i], axis=1) for i in range(len(seeds))], axis=0)  # (5, N)
        confs = np.stack([np.max(c_raw[i], axis=1) for i in range(len(seeds))], axis=0)
        wrong = preds != bench_labels[None, :]
        all_wrong = np.all(wrong, axis=0)
        same_wrong_pred = all_wrong & np.all(preds == preds[0:1, :], axis=0)
        unanimous_hc = same_wrong_pred & np.all(confs >= 0.80, axis=0)
        unanimous_hc_90 = same_wrong_pred & np.all(confs >= 0.90, axis=0)
        per_class_unanimous = [
            int(np.sum(unanimous_hc & (bench_labels == c))) for c in range(num_classes)
        ]
        # Sample up to 6 concrete worst failures for Observatory inspection
        ens_p = np.mean(c_raw, axis=0)
        order = np.argsort(-np.max(ens_p, axis=1) * unanimous_hc.astype(np.float64))
        examples = []
        for idx in order[:8]:
            if not unanimous_hc[idx]:
                continue
            examples.append(
                {
                    "group": int(bench_groups[idx]),
                    "true_class": classes[int(bench_labels[idx])],
                    "predicted_class": classes[int(preds[0, idx])],
                    "ensemble_conf": float(np.max(ens_p[idx])),
                    "min_seed_conf": float(np.min(confs[:, idx])),
                    "nominal_path": str(data["bench_paths__nominal"][idx]),
                    "shifted_path": str(data[f"bench_paths__{cond}"][idx]),
                }
            )
        unanimous_errors[cond] = {
            "n": int(len(bench_labels)),
            "all_5_wrong_count": int(np.sum(all_wrong)),
            "same_wrong_class_count": int(np.sum(same_wrong_pred)),
            "unanimous_hc80_count": int(np.sum(unanimous_hc)),
            "unanimous_hc80_rate": float(np.mean(unanimous_hc)),
            "unanimous_hc90_count": int(np.sum(unanimous_hc_90)),
            "per_class_unanimous_hc80": per_class_unanimous,
            "examples": examples,
        }

    # 5. Assemble complete machine-readable output
    metrics_out = {
        "schema_version": 1,
        "experiment": cfg["experiment"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(classes),
        "conditions": list(conditions),
        "condition_categories": cfg["condition_categories"],
        "seeds": seeds,
        "primary_alpha": primary_alpha,
        "conformal_alphas": alphas,
        "logits_sha256": sha256_file(logits_path),
        "temperatures_fitted_on_temp_cal": temperatures,
        "conformal_calibrators_fitted_on_cp_cal": conformal_models,
        "id_selective_thresholds_80cov": id_sel_thresholds,
        "id_test_exchangeable_ref": id_test_res,
        "conditions_eval": cond_results,
        "bootstrap_ci95": bootstrap_summary,
        "auroc_decomposition": auroc_decompositions,
        "wilson_conformal_ci95": wilson_conformal,
        "multiplicity_adjusted": multiplicity_adjusted,
        "unanimous_5seed_errors": unanimous_errors,
        "notes": {
            "exchangeability_warning": (
                "Finite-sample split conformal coverage P(Y in C(X)) >= 1 - alpha "
                "holds only under exchangeability between cp_cal and evaluation data; "
                "it does NOT hold unconditionally under distribution shifts."
            ),
            "temperature_scaling_invariance": (
                "Scalar temperature scaling z/T (T>0) preserves argmax predictions "
                "identically; it modifies calibration/confidence, not accuracy."
            ),
            "seed_variance_qualification": (
                "Seeds 0..4 vary initialization, batch order, and augmentation RNG on "
                "one fixed 1,800-image training split (conditional seed variation, "
                "not training-set sampling variance)."
            ),
        },
    }

    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    json_path = metrics_dir / "caustic_results.json"
    json_path.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    # Export flat CSV summary table for fast auditing and external verification
    csv_path = metrics_dir / "summary_conditions.csv"
    fieldnames = [
        "condition",
        "category",
        "cnn_mean_acc",
        "cnn_mean_delta_pp",
        "cnn_seed_sd",
        "ens_acc",
        "ens_macro_auc",
        "ens_raw_ece",
        "ens_ts_ece",
        "ens_raw_nll",
        "ens_ts_nll",
        "ens_raw_brier",
        "ens_ts_brier",
        "ens_ts_lac_cov90",
        "ens_ts_lac_size90",
        "ens_ts_lac_worst_cls_cov90",
        "ens_ts_aps_cov90",
        "ens_ts_mondrian_cov90",
        "ens_ts_mondrian_worst_cls_cov90",
        "ens_ts_msp_aurc",
        "ens_ts_mi_aurc",
        "ens_ts_msp_fail_auroc",
        "ens_ts_mi_fail_auroc",
        "ens_ts_hc80_err_rate",
        "ens_flip_rate",
        "ens_c_to_i",
        "ens_i_to_c",
        "ens_asymmetry",
        "unanimous_5seed_hc80",
        "radial_acc",
        "radial_ts_ece",
        "radial_ts_lac_cov90",
        "radial_ts_msp_aurc",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for cond in conditions:
            c = cond_results[cond]
            er = c["ensemble_raw"]
            et = c["ensemble_ts"]
            cp_et = c["conformal"]["ensemble_ts"][pkey]
            cp_rb = c["conformal"]["radial_ts"][pkey]
            pt = et["paired_transition"]
            writer.writerow(
                {
                    "condition": cond,
                    "category": cfg["condition_categories"][cond],
                    "cnn_mean_acc": round(c["seed_summary"]["raw"]["accuracy"]["mean"], 6),
                    "cnn_mean_delta_pp": round(bootstrap_summary[cond]["cnn_mean_delta_acc"]["point"] * 100.0, 4),
                    "cnn_seed_sd": round(c["seed_summary"]["raw"]["accuracy"]["sd"], 6),
                    "ens_acc": round(et["accuracy"], 6),
                    "ens_macro_auc": round(et["macro_auc"], 6),
                    "ens_raw_ece": round(er["ece"], 6),
                    "ens_ts_ece": round(et["ece"], 6),
                    "ens_raw_nll": round(er["nll"], 6),
                    "ens_ts_nll": round(et["nll"], 6),
                    "ens_raw_brier": round(er["brier"], 6),
                    "ens_ts_brier": round(et["brier"], 6),
                    "ens_ts_lac_cov90": round(cp_et["lac"]["empirical_coverage"], 6),
                    "ens_ts_lac_size90": round(cp_et["lac"]["avg_set_size"], 6),
                    "ens_ts_lac_worst_cls_cov90": round(cp_et["lac"]["worst_class_coverage"], 6),
                    "ens_ts_aps_cov90": round(cp_et["aps"]["empirical_coverage"], 6),
                    "ens_ts_mondrian_cov90": round(cp_et["mondrian_lac"]["empirical_coverage"], 6),
                    "ens_ts_mondrian_worst_cls_cov90": round(cp_et["mondrian_lac"]["worst_class_coverage"], 6),
                    "ens_ts_msp_aurc": round(et["selective"]["msp_uncertainty"]["aurc"], 6),
                    "ens_ts_mi_aurc": round(et["selective"]["mutual_information"]["aurc"], 6),
                    "ens_ts_msp_fail_auroc": round(et["selective"]["msp_uncertainty"]["failure_auroc"], 6),
                    "ens_ts_mi_fail_auroc": round(et["selective"]["mutual_information"]["failure_auroc"], 6),
                    "ens_ts_hc80_err_rate": round(et["high_confidence_errors"]["0.80"]["fraction_of_all"], 6),
                    "ens_flip_rate": round(pt["flip_rate"], 6),
                    "ens_c_to_i": pt["correct_to_incorrect"],
                    "ens_i_to_c": pt["incorrect_to_correct"],
                    "ens_asymmetry": round(pt["asymmetry_index"], 6),
                    "unanimous_5seed_hc80": unanimous_errors[cond]["unanimous_hc80_count"],
                    "radial_acc": round(c["radial_ts"]["accuracy"], 6),
                    "radial_ts_ece": round(c["radial_ts"]["ece"], 6),
                    "radial_ts_lac_cov90": round(cp_rb["lac"]["empirical_coverage"], 6),
                    "radial_ts_msp_aurc": round(c["radial_ts"]["selective"]["msp_uncertainty"]["aurc"], 6),
                }
            )

    # Export concise verified results table with CIs & Holm-Bonferroni adjusted p-values
    verified_csv = metrics_dir / "verified_results_table.csv"
    vfields = [
        "condition", "category", "ens_acc", "ens_acc_ci95", "ens_macro_auc",
        "ens_raw_ece", "ens_ts_ece", "ens_post_ts_ece", "ens_ts_nll", "ens_post_ts_nll",
        "lac90_marg_ci95", "lac90_worst_cls_wilson_ci95", "aps90_marg", "aps90_empty",
        "mi_pooled_auroc_ci95", "mi_within_auroc_ci95", "mi_cross_auroc",
        "msp_auroc_ci95", "mi_minus_msp_ci95", "mi_minus_msp_p_holm", "mi_vs_050_p_holm",
        "flip_rate", "asymmetry_index", "unanimous_5seed_hc80",
    ]
    with open(verified_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=vfields)
        writer.writeheader()
        for cond in conditions:
            c = cond_results[cond]
            bs = bootstrap_summary[cond]
            et = c["ensemble_ts"]
            er = c["ensemble_raw"]
            ep = c["ensemble_post_ts"]
            cp = c["conformal"]["ensemble_ts"][pkey]
            dec = auroc_decompositions[cond]
            w_cls = wilson_conformal[cond]["per_class_lac90"]
            worst_i = int(np.argmin([w["prop"] for w in w_cls]))
            wc = w_cls[worst_i]
            mw = dec["mi_within_ci95"]
            mc = dec["mutual_information"]["cross_auroc"]
            writer.writerow({
                "condition": cond,
                "category": cfg["condition_categories"][cond],
                "ens_acc": f"{et['accuracy']:.4f}",
                "ens_acc_ci95": f"[{bs['ensemble_acc']['ci95_low']:.3f}, {bs['ensemble_acc']['ci95_high']:.3f}]",
                "ens_macro_auc": f"{et['macro_auc']:.4f}",
                "ens_raw_ece": f"{er['ece']:.4f}",
                "ens_ts_ece": f"{et['ece']:.4f}",
                "ens_post_ts_ece": f"{ep['ece']:.4f}",
                "ens_ts_nll": f"{et['nll']:.4f}",
                "ens_post_ts_nll": f"{ep['nll']:.4f}",
                "lac90_marg_ci95": f"{cp['lac']['empirical_coverage']:.3f} [{bs['ensemble_ts_lac_cov']['ci95_low']:.3f}, {bs['ensemble_ts_lac_cov']['ci95_high']:.3f}]",
                "lac90_worst_cls_wilson_ci95": f"{classes[worst_i]}={wc['prop']:.3f} [{wc['ci95_low']:.3f}, {wc['ci95_high']:.3f}]",
                "aps90_marg": f"{cp['aps']['empirical_coverage']:.4f}",
                "aps90_empty": f"{cp['aps']['empty_rate']:.4f}",
                "mi_pooled_auroc_ci95": f"{bs['ensemble_ts_mi_fail_auroc']['point']:.3f} [{bs['ensemble_ts_mi_fail_auroc']['ci95_low']:.3f}, {bs['ensemble_ts_mi_fail_auroc']['ci95_high']:.3f}]",
                "mi_within_auroc_ci95": (f"{mw['point']:.3f} [{mw['ci95_low']:.3f}, {mw['ci95_high']:.3f}]" if mw else "n/a"),
                "mi_cross_auroc": (f"{mc:.3f}" if mc is not None else "n/a"),
                "msp_auroc_ci95": f"{bs['ensemble_ts_msp_fail_auroc']['point']:.3f} [{bs['ensemble_ts_msp_fail_auroc']['ci95_low']:.3f}, {bs['ensemble_ts_msp_fail_auroc']['ci95_high']:.3f}]",
                "mi_minus_msp_ci95": f"{bs['ensemble_ts_mi_minus_msp_auroc']['point']:+.3f} [{bs['ensemble_ts_mi_minus_msp_auroc']['ci95_low']:+.3f}, {bs['ensemble_ts_mi_minus_msp_auroc']['ci95_high']:+.3f}]",
                "mi_minus_msp_p_holm": f"{holm_mi_minus_msp[cond]:.4f}",
                "mi_vs_050_p_holm": f"{holm_mi_vs_half[cond]:.4f}",
                "flip_rate": f"{et['paired_transition']['flip_rate']:.4f}",
                "asymmetry_index": f"{et['paired_transition']['asymmetry_index']:+.4f}",
                "unanimous_5seed_hc80": unanimous_errors[cond]["unanimous_hc80_count"],
            })

    return metrics_out


def verify_saved_results(logits_path: Path, results_json_path: Path) -> dict[str, Any]:
    """Independently recalculate key headline metrics straight from raw logits and assert match."""
    data = np.load(logits_path, allow_pickle=False)
    res = json.loads(results_json_path.read_text(encoding="utf-8"))
    seeds = res["seeds"]
    temps = res["temperatures_fitted_on_temp_cal"]
    y_bench = data["bench_labels"]
    y_id = data["part_labels__id_test"]
    pkey = f"{res['primary_alpha']:.2f}"

    checks: list[dict[str, Any]] = []
    max_err = 0.0

    def _check(label: str, computed: float, recorded: float, tol: float = 1e-10) -> None:
        nonlocal max_err
        diff = abs(computed - recorded)
        max_err = max(max_err, diff)
        checks.append({"check": label, "computed": computed, "recorded": recorded, "diff": diff, "ok": diff <= tol})

    # Verify exchangeable ID test accuracy, NLL, ECE, and LAC conformal coverage
    id_ens_ts = np.mean([softmax(data[f"logits__cnn_seed{s}__id_test"], temps[f"cnn_seed{s}"]) for s in seeds], axis=0)
    _check("id_test.ens_ts.acc", float(np.mean(np.argmax(id_ens_ts, axis=1) == y_id)), res["id_test_exchangeable_ref"]["ensemble_ts"]["accuracy"])
    _check("id_test.ens_ts.nll", nll_score(id_ens_ts, y_id), res["id_test_exchangeable_ref"]["ensemble_ts"]["nll"])
    qhat_id = res["conformal_calibrators_fitted_on_cp_cal"]["ensemble_ts"][pkey]["lac"]["qhat"]
    id_cov = float(np.mean((1.0 - id_ens_ts[np.arange(len(y_id)), y_id]) <= qhat_id))
    _check("id_test.ens_ts.lac_cov90", id_cov, res["id_test_exchangeable_ref"]["conformal"]["ensemble_ts"][pkey]["lac"]["empirical_coverage"])

    # Verify every benchmark condition
    for cond in res["conditions"]:
        ens_ts = np.mean([softmax(data[f"logits__cnn_seed{s}__{cond}"], temps[f"cnn_seed{s}"]) for s in seeds], axis=0)
        c_rec = res["conditions_eval"][cond]
        _check(f"{cond}.ens_ts.acc", float(np.mean(np.argmax(ens_ts, axis=1) == y_bench)), c_rec["ensemble_ts"]["accuracy"])
        _check(f"{cond}.ens_ts.ece", expected_calibration_error(ens_ts, y_bench, n_bins=10)["ece"], c_rec["ensemble_ts"]["ece"])
        cov = float(np.mean((1.0 - ens_ts[np.arange(len(y_bench)), y_bench]) <= qhat_id))
        _check(f"{cond}.ens_ts.lac_cov90", cov, c_rec["conformal"]["ensemble_ts"][pkey]["lac"]["empirical_coverage"])
        # Confirm temperature scaling argmax invariance across all 5 seeds
        for s in seeds:
            p_raw = softmax(data[f"logits__cnn_seed{s}__{cond}"], 1.0)
            p_ts = softmax(data[f"logits__cnn_seed{s}__{cond}"], temps[f"cnn_seed{s}"])
            _check(f"{cond}.seed{s}.ts_argmax_inv", float(np.mean(np.argmax(p_raw, axis=1) == np.argmax(p_ts, axis=1))), 1.0)

    all_ok = all(c["ok"] for c in checks)
    return {
        "total_checks": len(checks),
        "failed_checks": sum(1 for c in checks if not c["ok"]),
        "max_abs_diff": max_err,
        "all_ok": all_ok,
    }
