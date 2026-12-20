"""Publication-grade dark-obsidian scientific figures for CAUSTIC."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# CAUSTIC visual identity: obsidian, graphite, off-white, restrained amber accents
BG = "#08090C"
PANEL = "#101216"
GRID = "#23262E"
TEXT = "#EDEDEF"
MUTED = "#9095A2"
ACCENT_BLUE = "#B8BECB"      # cool graphite-slate for neutral reference series
ACCENT_VIOLET = "#D99B38"    # restrained scientific amber (primary emphasis)
ACCENT_CYAN = "#E5E7EB"      # crisp off-white
ACCENT_AMBER = "#D99B38"     # warm amber
ACCENT_CORAL = "#C2594B"     # muted terracotta-crimson for failure states
ACCENT_GREEN = "#8BA89E"     # muted sage-slate for nominal/valid reference

COND_LABELS = {
    "nominal": "Nominal",
    "noise_redraw": "Noise Redraw",
    "psf_012": 'PSF 0.12"',
    "psf_016": 'PSF 0.16"',
    "bkg_002": "Bkg 0.02",
    "bkg_003": "Bkg 0.03",
    "mass_0975": "Mass 0.975×",
    "mass_1025": "Mass 1.025×",
    "mass_105": "Mass 1.05×",
    "mass_095": "Mass 0.95×",
    "ring_matched": "Ring-Matched",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "axes.linewidth": 0.9,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.facecolor": "#12151E",
            "legend.edgecolor": GRID,
            "legend.labelcolor": TEXT,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
            "savefig.dpi": 200,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.22)
        paths.append(p)
    plt.close(fig)
    return paths


def fig1_reliability_atlas(res: dict[str, Any], out_dir: Path) -> list[Path]:
    """Heatmap atlas across all 11 shift conditions and 8 reliability metrics."""
    conds = res["conditions"]
    pkey = f"{res['primary_alpha']:.2f}"
    cols = [
        ("Acc", "ens_acc", "high"),
        ("Macro AUC", "auc", "high"),
        ("ECE\n(raw)", "raw_ece", "low"),
        ("ECE\n(post-TS)", "post_ece", "low"),
        ("NLL\n(post-TS)", "post_nll", "low"),
        ("LAC@90\nMarginal", "lac_cov", "high"),
        ("LAC@90\nWorst Cls", "lac_worst", "high"),
        ("MSP Fail\nAUROC", "msp_auroc", "high"),
        ("Unan. 5-Seed\nErr≥0.80", "unan", "low"),
    ]

    raw_mat = np.zeros((len(conds), len(cols)), dtype=np.float64)
    norm_mat = np.zeros_like(raw_mat)
    for i, c in enumerate(conds):
        ce = res["conditions_eval"][c]
        et = ce["ensemble_ts"]
        er = ce["ensemble_raw"]
        ep = ce["ensemble_post_ts"]
        cp = ce["conformal"]["ensemble_ts"][pkey]["lac"]
        raw_mat[i] = [
            et["accuracy"],
            et["macro_auc"],
            er["ece"],
            ep["ece"],
            ep["nll"],
            cp["empirical_coverage"],
            cp["worst_class_coverage"],
            et["selective"]["msp_uncertainty"]["failure_auroc"],
            res["unanimous_5seed_errors"][c]["unanimous_hc80_count"],
        ]

    # Normalize each column to [0=worst, 1=best] for perceptual health color
    for j, (_, _, direction) in enumerate(cols):
        v = raw_mat[:, j]
        lo, hi = float(np.min(v)), float(np.max(v))
        if hi == lo:
            norm_mat[:, j] = 0.5
        elif direction == "high":
            norm_mat[:, j] = (v - lo) / (hi - lo)
        else:
            norm_mat[:, j] = (hi - v) / (hi - lo)

    cmap = LinearSegmentedColormap.from_list(
        "caustic_health", ["#5A231E", "#3B2020", "#1E2026", "#2A2E37", "#434A57", "#9C7A3C", "#D99B38"]
    )
    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    im = ax.imshow(norm_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([t[0] for t in cols], fontsize=9, color=TEXT)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([COND_LABELS[c] for c in conds], fontsize=9.5, color=TEXT)

    for i in range(len(conds)):
        for j in range(len(cols)):
            val = raw_mat[i, j]
            txt = f"{int(val)}" if j == 8 else f"{val:.3f}"
            ax.text(
                j, i, txt,
                ha="center", va="center", fontsize=8.4,
                fontweight="bold" if j in (0, 6, 8) else "normal",
                color="#F8FAFC" if norm_mat[i, j] < 0.78 else "#041016",
            )

    # Subtle group dividers (reference / observational / physical)
    for y_div in (1.5, 5.5, 9.5):
        ax.axhline(y_div, color=BG, linewidth=2.6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Worst", "Mid", "Best"])
    cbar.outline.set_edgecolor(GRID)

    fig.suptitle("CAUSTIC — Model I Observational & Physical Reliability Atlas (5-Seed CNN Ensemble)",
                 fontsize=12.4, fontweight="bold", x=0.06, ha="left", y=1.075)
    ax.set_title("Column-normalized health (green = best, red = worst) · 100 paired groups × 3 classes per condition · Zero target tuning",
                 fontsize=8.6, color=MUTED, pad=30, loc="left")
    return _save_both(fig, out_dir, "fig1_reliability_atlas")


def fig2_conformal_collapse(res: dict[str, Any], out_dir: Path) -> list[Path]:
    """Marginal vs class-conditional Split Conformal coverage (alpha=0.10, target 90%)."""
    conds = ["id_test"] + list(res["conditions"])
    labels = ["ID Test\n(n=1,200)"] + [COND_LABELS[c] for c in res["conditions"]]
    pkey = f"{res['primary_alpha']:.2f}"

    def _get(ckey: str) -> dict[str, Any]:
        return res["id_test_exchangeable_ref"] if ckey == "id_test" else res["conditions_eval"][ckey]

    marg_lac = [_get(c)["conformal"]["ensemble_ts"][pkey]["lac"]["empirical_coverage"] for c in conds]
    marg_aps = [_get(c)["conformal"]["ensemble_ts"][pkey]["aps"]["empirical_coverage"] for c in conds]
    marg_mon = [_get(c)["conformal"]["ensemble_ts"][pkey]["mondrian_lac"]["empirical_coverage"] for c in conds]
    cls_no = [_get(c)["conformal"]["ensemble_ts"][pkey]["lac"]["per_class_coverage"][0] for c in conds]
    cls_cdm = [_get(c)["conformal"]["ensemble_ts"][pkey]["lac"]["per_class_coverage"][1] for c in conds]
    cls_ax = [_get(c)["conformal"]["ensemble_ts"][pkey]["lac"]["per_class_coverage"][2] for c in conds]

    x = np.arange(len(conds))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 7.6), sharex=True, gridspec_kw={"hspace": 0.24})

    # Panel A: Marginal coverage with 100-group cluster bootstrap 95% CIs on LAC
    yerr_lo = [0.0]
    yerr_hi = [0.0]
    for c in res["conditions"]:
        b = res["bootstrap_ci95"][c]["ensemble_ts_lac_cov"]
        yerr_lo.append(max(0.0, b["point"] - b["ci95_low"]))
        yerr_hi.append(max(0.0, b["ci95_high"] - b["point"]))

    ax1.axhline(0.90, color=ACCENT_GREEN, linestyle="--", linewidth=1.2, alpha=0.9, label="Nominal target (1 − α = 0.90)")
    ax1.axhspan(0.87, 0.93, color=ACCENT_GREEN, alpha=0.06)
    ax1.errorbar(x - 0.16, marg_lac, yerr=[yerr_lo, yerr_hi], fmt="o", color=ACCENT_BLUE, markersize=6.5,
                 capsize=3, linewidth=1.5, label="LAC marginal (95% group-bootstrap CI)")
    ax1.plot(x, marg_aps, "s", color=ACCENT_VIOLET, markersize=5.8, label="APS marginal (deterministic)")
    ax1.plot(x + 0.16, marg_mon, "^", color=ACCENT_AMBER, markersize=6.0, label="Mondrian LAC marginal")
    ax1.axvline(0.5, color=MUTED, linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_ylim(-0.04, 1.07)
    ax1.set_ylabel("Empirical Coverage")
    ax1.set_title("A. Marginal Split Conformal Coverage — Valid on Exchangeable ID Test, Collapses Under Shift", loc="left", fontsize=10.2, pad=8)
    ax1.grid(axis="y", alpha=0.55)
    ax1.legend(loc="lower left", ncol=2, frameon=True, fontsize=8.4)

    # Panel B: Class-conditional coverage of LAC exposing hidden blind spots!
    ax2.axhline(0.90, color=ACCENT_GREEN, linestyle="--", linewidth=1.2, alpha=0.9)
    ax2.plot(x, cls_no, "-o", color=ACCENT_CYAN, linewidth=1.8, markersize=5.5, label="no_sub coverage")
    ax2.plot(x, cls_cdm, "-s", color=ACCENT_AMBER, linewidth=1.8, markersize=5.5, label="cdm coverage")
    ax2.plot(x, cls_ax, "-^", color=ACCENT_CORAL, linewidth=1.8, markersize=5.8, label="axion coverage")
    ax2.axvline(0.5, color=MUTED, linestyle=":", linewidth=1.0, alpha=0.7)

    # Annotate the sharpest blind spots clearly without touching lines or legend
    spots = [
        (4, cls_ax[4], "axion 0.46\n(marg 0.81)", (0, -32)),
        (5, cls_cdm[5], "cdm 0.01\n(marg 0.65)", (14, 28)),
        (9, cls_no[9], "no_sub 0.00", (0, 22)),
        (11, cls_ax[11], "axion 0.00", (-26, 30)),
    ]
    for xi, yi, txt, off in spots:
        ax2.annotate(
            txt, xy=(xi, yi), xytext=off, textcoords="offset points",
            fontsize=7.8, color=TEXT, ha="center",
            bbox={"facecolor": "#0F1117", "edgecolor": GRID, "pad": 2.0, "alpha": 0.9},
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7},
        )

    ax2.set_ylim(-0.08, 1.12)
    ax2.set_ylabel("Per-Class Coverage (LAC)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
    ax2.set_title("B. Marginal Coverage Hides Catastrophic Class-Conditional Collapse (LAC, α = 0.10)", loc="left", fontsize=10.2, pad=22)
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="lower right", ncol=3, frameon=True, fontsize=8.2, bbox_to_anchor=(1.0, 1.01))

    fig.suptitle("Split Conformal Prediction: Exchangeable Validity vs. Class-Asymmetric Shift Breakdown",
                 fontsize=12.6, fontweight="bold", x=0.06, ha="left", y=0.98)
    return _save_both(fig, out_dir, "fig2_conformal_collapse")


def fig3_calibration_paradox(res: dict[str, Any], out_dir: Path) -> list[Path]:
    """ECE illusion & nominal temperature-sharpening backfire + reliability diagrams."""
    conds = ["id_test", "nominal", "noise_redraw", "psf_012", "psf_016", "bkg_002", "bkg_003", "mass_0975", "mass_1025", "mass_105", "mass_095", "ring_matched"]
    lbls = ["ID Test"] + [COND_LABELS[c] for c in conds[1:]]

    def _get(c: str) -> dict[str, Any]:
        return res["id_test_exchangeable_ref"] if c == "id_test" else res["conditions_eval"][c]

    x = np.arange(len(conds))
    fig = plt.figure(figsize=(12.2, 7.8))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.15, 1.0], hspace=0.44, wspace=0.28)

    # Top-left: ECE across raw vs member-TS vs post-TS
    ax_ece = fig.add_subplot(gs[0, :2])
    ax_ece.plot(x, [_get(c)["ensemble_raw"]["ece"] for c in conds], "-o", color=MUTED, lw=1.6, ms=4.8, label="Ensemble raw")
    ax_ece.plot(x, [_get(c)["ensemble_ts"]["ece"] for c in conds], "-s", color=ACCENT_BLUE, lw=1.8, ms=5.0, label="Ensemble (member TS)")
    ax_ece.plot(x, [_get(c)["ensemble_post_ts"]["ece"] for c in conds], "-^", color=ACCENT_VIOLET, lw=2.0, ms=5.4,
                label=f"Ensemble (post-TS, T={res['temperatures_fitted_on_temp_cal']['ensemble_post_ts']:.2f})")
    ax_ece.annotate("ECE illusion:\n0.14 → 0.03\nwhile acc −12 pp", xy=(4, _get("psf_016")["ensemble_ts"]["ece"]),
                    xytext=(2.3, 0.27), fontsize=7.6, color=ACCENT_AMBER, ha="center",
                    arrowprops={"arrowstyle": "->", "color": ACCENT_AMBER, "lw": 0.9})
    ax_ece.set_xticks(x)
    ax_ece.set_xticklabels(lbls, rotation=32, ha="right", fontsize=7.8)
    ax_ece.set_ylabel("ECE (10 bins)")
    ax_ece.set_title("A. Top-Label ECE: Post-TS Helps ID, Worsens Shifts", loc="left", fontsize=9.8, pad=7)
    ax_ece.grid(axis="y", alpha=0.55)
    ax_ece.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Top-right: NLL comparison (CNN post-TS vs raw + radial inset annotation)
    ax_nll = fig.add_subplot(gs[0, 2:])
    ax_nll.plot(x, [_get(c)["ensemble_raw"]["nll"] for c in conds], "-o", color=MUTED, lw=1.6, ms=4.8, label="Ensemble raw")
    ax_nll.plot(x, [_get(c)["ensemble_ts"]["nll"] for c in conds], "-s", color=ACCENT_BLUE, lw=1.8, ms=5.0, label="Ensemble (member TS)")
    ax_nll.plot(x, [_get(c)["ensemble_post_ts"]["nll"] for c in conds], "-^", color=ACCENT_CORAL, lw=2.0, ms=5.4, label="Ensemble (post-TS)")
    ax_nll.set_xticks(x)
    ax_nll.set_xticklabels(lbls, rotation=32, ha="right", fontsize=7.8)
    ax_nll.set_ylabel("Negative Log-Likelihood (NLL)")
    ax_nll.set_title("B. Proper Scoring Rule (NLL): Sharpening Backfires OOD", loc="left", fontsize=9.8, pad=7)
    ax_nll.grid(axis="y", alpha=0.55)
    ax_nll.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax_nll.text(0.98, 0.06, "Radial TS (T=0.18):\nID ECE 0.331 → 0.024\nbut Bkg 0.03 NLL = 17.89",
                transform=ax_nll.transAxes, ha="right", va="bottom", fontsize=7.3,
                color=ACCENT_AMBER, bbox={"facecolor": "#171B26", "edgecolor": GRID, "pad": 4})

    # Bottom row: 4 reliability diagrams comparing member-TS vs post-TS
    for idx, ckey in enumerate(["id_test", "psf_016", "bkg_002", "ring_matched"]):
        ax = fig.add_subplot(gs[1, idx])
        ax.plot([0, 1], [0, 1], "--", color=ACCENT_GREEN, lw=1.0, alpha=0.8, label="Perfect")
        for mkey, col, mk, lbl in (
            ("ensemble_ts", ACCENT_BLUE, "s", "Member TS"),
            ("ensemble_post_ts", ACCENT_VIOLET, "^", "Post-TS"),
        ):
            bins = [b for b in _get(ckey)[mkey]["reliability_bins"] if b["count"] >= 5]
            xs = [b["mean_confidence"] for b in bins]
            ys = [b["accuracy"] for b in bins]
            ax.plot(xs, ys, f"-{mk}", color=col, lw=1.5, ms=4.8, label=lbl)
        title = "ID Test (n=1,200)" if ckey == "id_test" else COND_LABELS[ckey]
        ax.set_title(title, fontsize=9.3, color=TEXT, pad=6)
        ax.set_xlim(0.28, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Mean Confidence", fontsize=8.2)
        if idx == 0:
            ax.set_ylabel("Empirical Accuracy", fontsize=8.2)
            ax.legend(loc="upper left", fontsize=7.2, frameon=True)
        ax.grid(alpha=0.5)

    fig.suptitle("Calibration Paradox: Nominal Temperature Sharpening & the ECE Illusion",
                 fontsize=12.6, fontweight="bold", x=0.06, ha="left", y=0.98)
    return _save_both(fig, out_dir, "fig3_calibration_paradox")


def fig4_selective_prediction(res: dict[str, Any], out_dir: Path) -> list[Path]:
    """Risk-coverage curves and failure-detection AUROC comparison across uncertainty signals."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    # Panel A: Risk-coverage curves on 3 diagnostic regimes (ensemble_ts)
    regimes = [
        ("psf_016", 'PSF 0.16" (ranking intact)', ACCENT_BLUE, "-"),
        ("mass_1025", "Mass 1.025× (seeds disagree)", ACCENT_AMBER, "-"),
        ("ring_matched", "Ring-Matched (collapse)", ACCENT_CORAL, "-"),
    ]
    for ckey, lbl, col, ls in regimes:
        sel = res["conditions_eval"][ckey]["ensemble_ts"]["selective"]
        msp = sel["msp_uncertainty"]
        mi = sel["mutual_information"]
        ax1.plot(msp["curve_coverages"], msp["curve_risks"], ls, color=col, lw=2.0, label=f"{lbl} — MSP (AURC {msp['aurc']:.3f})")
        ax1.plot(mi["curve_coverages"], mi["curve_risks"], "--", color=col, lw=1.4, alpha=0.85, label=f"{lbl} — MI (AURC {mi['aurc']:.3f})")
    ax1.set_xlabel("Coverage (Fraction Accepted)")
    ax1.set_ylabel("Selective Risk (Error Rate)")
    ax1.set_title("A. Risk–Coverage Curves: MSP (solid) vs. Mutual Information (dashed)", loc="left", fontsize=9.8, pad=44)
    ax1.set_xlim(0.05, 1.02)
    ax1.set_ylim(-0.02, 0.74)
    ax1.grid(alpha=0.55)
    ax1.legend(loc="lower left", ncol=2, fontsize=6.8, frameon=True, bbox_to_anchor=(0.0, 1.01))

    # Panel B: Failure-detection AUROC heatmap (uncertainty method x condition)
    conds = res["conditions"]
    methods = [
        ("msp_uncertainty", "MSP"),
        ("margin_uncertainty", "Margin"),
        ("total_entropy", "Total H"),
        ("expected_entropy", "Exp. H"),
        ("mutual_information", "MI (Epist.)"),
        ("vote_disagreement", "Vote Dis."),
    ]
    mat = np.array(
        [[res["conditions_eval"][c]["ensemble_ts"]["selective"][m]["failure_auroc"] for m, _ in methods] for c in conds],
        dtype=np.float64,
    )
    cmap = LinearSegmentedColormap.from_list("auroc_div", ["#6E2922", "#1B1E24", "#464C59", "#B98532", "#E3AE54"])
    im = ax2.imshow(mat, cmap=cmap, vmin=0.40, vmax=0.92, aspect="auto")
    ax2.set_xticks(range(len(methods)))
    ax2.set_xticklabels([lbl for _, lbl in methods], fontsize=8.0, rotation=22, ha="right", color=TEXT)
    ax2.set_yticks(range(len(conds)))
    ax2.set_yticklabels([COND_LABELS[c] for c in conds], fontsize=8.6, color=TEXT)
    for i in range(len(conds)):
        for j in range(len(methods)):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.8,
                     fontweight="bold" if (v < 0.50 or v >= 0.85) else "normal",
                     color="#F8FAFC" if v < 0.80 else "#041016")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("Failure-Detection AUROC", fontsize=8.3, color=MUTED)
    cbar.outline.set_edgecolor(GRID)
    ax2.set_title("B. Failure-Detection AUROC (0.50 = random)", loc="left", fontsize=9.8, pad=8)

    fig.suptitle("Selective Prediction Under Shift: When Uncertainty Works — and When Epistemic MI Fails",
                 fontsize=12.4, fontweight="bold", x=0.06, ha="left", y=1.08)
    return _save_both(fig, out_dir, "fig4_selective_prediction")


def fig5_paired_transitions(res: dict[str, Any], out_dir: Path) -> list[Path]:
    """Paired clean-to-shifted transition breakdown and directional asymmetry."""
    conds = res["conditions"][1:]  # skip nominal self-comparison
    labels = [COND_LABELS[c] for c in conds]
    pts = [res["conditions_eval"][c]["ensemble_ts"]["paired_transition"] for c in conds]

    y = np.arange(len(conds))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.4), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.14})

    c2c = np.array([p["correct_to_correct"] for p in pts]) / 3.0
    i2c = np.array([p["incorrect_to_correct"] for p in pts]) / 3.0
    c2i = np.array([p["correct_to_incorrect"] for p in pts]) / 3.0
    i2i = np.array([p["incorrect_to_incorrect"] for p in pts]) / 3.0

    ax1.barh(y, c2c, color=ACCENT_GREEN, alpha=0.85, label="Correct → Correct")
    ax1.barh(y, i2c, left=c2c, color=ACCENT_CYAN, alpha=0.85, label="Incorrect → Correct")
    ax1.barh(y, c2i, left=c2c + i2c, color=ACCENT_CORAL, alpha=0.90, label="Correct → Incorrect")
    ax1.barh(y, i2i, left=c2c + i2c + c2i, color="#475569", alpha=0.85, label="Incorrect → Incorrect")
    for yi, p in enumerate(pts):
        ax1.text(101.2, yi, f"flip {p['flip_rate']*100:.1f}%", va="center", ha="left", fontsize=7.8, color=MUTED)
    ax1.set_xlim(0, 118)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0, color=TEXT)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of 300 Paired Sources (%)")
    ax1.set_title("A. Paired Source Transitions (Nominal → Shifted)", loc="left", fontsize=9.9, pad=8)
    ax1.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True, bbox_to_anchor=(1.0, 1.07))

    # Panel B: Induced high-confidence errors (C->I with conf>=0.80) + Asymmetry Index
    ind_hc = [p["induced_high_conf_errors"] for p in pts]
    asym = [p["asymmetry_index"] for p in pts]
    bars = ax2.barh(y, ind_hc, color=ACCENT_VIOLET, alpha=0.85, height=0.58, label="Induced HC errors (C→I, conf ≥ 0.80)")
    for yi, (cnt, a) in enumerate(zip(ind_hc, asym)):
        ax2.text(cnt + 1.2, yi, f"{cnt}  (asym {a:+.2f})", va="center", ha="left", fontsize=7.8, color=TEXT)
    ax2.set_xlim(0, 88)
    ax2.set_xlabel("Count of Newly Induced High-Confidence Errors (of 300)")
    ax2.set_title("B. Silent Drift: Induced Confident Errors & Asymmetry", loc="left", fontsize=9.9, pad=8)
    ax2.grid(axis="x", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, bbox_to_anchor=(1.0, 1.07))

    fig.suptitle("Paired Prediction Instability: Separating Stochastic Noise From Directional Failure",
                 fontsize=12.4, fontweight="bold", x=0.06, ha="left", y=1.06)
    return _save_both(fig, out_dir, "fig5_paired_transitions")


def fig6_scientific_failure_gallery(res: dict[str, Any], out_dir: Path, bench_dir: Path | None = None) -> list[Path]:
    """Side-by-side real simulated lensing images for concrete unanimous 5-seed confident errors.

    Uses raw ``.npy`` files if ``bench_dir`` is provided and exists; otherwise
    falls back cleanly to the bundled PNG triplets inside ``observatory/data/images/``
    so any fresh clone can regenerate all six figures without local raw datasets.
    """
    from PIL import Image

    chosen_conds = ["bkg_002", "mass_095", "ring_matched"]
    rows = []
    for c in chosen_conds:
        ex = res["unanimous_5seed_errors"][c]["examples"]
        if ex:
            rows.append((c, ex[0]))
    if not rows:
        return []

    bundled_img_dir = out_dir.parents[1] / "observatory" / "data" / "images"
    use_raw = bench_dir is not None and bench_dir.exists()
    use_bundled = bundled_img_dir.exists()
    if not (use_raw or use_bundled):
        return []

    fig, axes = plt.subplots(len(rows), 3, figsize=(9.6, 3.0 * len(rows) + 0.6))
    if len(rows) == 1:
        axes = axes[None, :]

    for r, (cond, ex) in enumerate(rows):
        stem = f"{cond}_g{ex['group']:03d}_{ex['true_class']}_0"
        if use_raw and (bench_dir / ex["nominal_path"]).exists() and (bench_dir / ex["shifted_path"]).exists():
            nom = np.load(bench_dir / ex["nominal_path"], allow_pickle=False).astype(np.float64)
            shf = np.load(bench_dir / ex["shifted_path"], allow_pickle=False).astype(np.float64)
            diff = shf - nom
            vmin, vmax = float(np.percentile(nom, 1)), float(np.percentile(nom, 99.5))
            dmax = max(1e-6, float(np.percentile(np.abs(diff), 99.5)))
            axes[r, 0].imshow(nom, cmap="inferno", vmin=vmin, vmax=vmax, origin="lower")
            axes[r, 1].imshow(shf, cmap="inferno", vmin=vmin, vmax=vmax, origin="lower")
            axes[r, 2].imshow(diff, cmap="coolwarm", vmin=-dmax, vmax=dmax, origin="lower")
        elif use_bundled and (bundled_img_dir / f"{stem}_nom.png").exists():
            axes[r, 0].imshow(np.asarray(Image.open(bundled_img_dir / f"{stem}_nom.png")))
            axes[r, 1].imshow(np.asarray(Image.open(bundled_img_dir / f"{stem}_shf.png")))
            axes[r, 2].imshow(np.asarray(Image.open(bundled_img_dir / f"{stem}_diff.png")))
        else:
            return []

        axes[r, 0].set_title(f"Nominal · grp {ex['group']:03d} ({ex['true_class']})", fontsize=8.8, color=TEXT)
        axes[r, 1].set_title(f"{COND_LABELS[cond]} · pred {ex['predicted_class']} ({ex['ensemble_conf']*100:.1f}%)", fontsize=8.8, color=ACCENT_CORAL)
        axes[r, 2].set_title("Difference (shifted − nominal)", fontsize=8.8, color=MUTED)
        for j in range(3):
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])

    fig.suptitle("Concrete Unanimous 5-Seed High-Confidence Errors (Real Simulated Model I Cutouts)",
                 fontsize=12.0, fontweight="bold", x=0.06, ha="left", y=0.99)
    return _save_both(fig, out_dir, "fig6_scientific_failure_gallery")


def generate_all_figures(
    results_path: Path,
    logits_path: Path,
    out_dir: Path,
    *,
    bench_dir: Path | None = None,
) -> list[Path]:
    _ = logits_path  # reserved for future raw-logit diagnostic plots
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = json.loads(results_path.read_text(encoding="utf-8"))
    paths: list[Path] = []
    paths.extend(fig1_reliability_atlas(res, out_dir))
    paths.extend(fig2_conformal_collapse(res, out_dir))
    paths.extend(fig3_calibration_paradox(res, out_dir))
    paths.extend(fig4_selective_prediction(res, out_dir))
    paths.extend(fig5_paired_transitions(res, out_dir))
    paths.extend(fig6_scientific_failure_gallery(res, out_dir, bench_dir=bench_dir))
    return paths
