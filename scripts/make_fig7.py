"""Generate fig7_simpsons_and_temp_backfire.(png|svg) using CAUSTIC's obsidian/amber style."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
from caustic.figures import (  # noqa: E402
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CORAL,
    ACCENT_GREEN,
    BG,
    GRID,
    MUTED,
    PANEL,
    TEXT,
    _apply_style,
)


def main() -> None:
    _apply_style()
    diag = json.loads((_ROOT / "results" / "metrics" / "caustic_diagnostics_v1.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=200)
    fig.patch.set_facecolor(BG)

    # Panel A: Exact Mann-Whitney Simpson's paradox in epistemic MI (raw_prob_avg)
    labels = ["PSF 0.16\"\n(reverses ↓)", "Mass 0.95×\n(inflates ↑)"]
    x = np.arange(len(labels))
    w = 0.25
    psf = diag["epistemic_mi_simpsons_decomposition"]["psf_016"]
    m95 = diag["epistemic_mi_simpsons_decomposition"]["mass_095"]

    within_vals = [psf["within_auroc"], m95["within_auroc"]]
    cross_vals = [psf["cross_auroc"], m95["cross_auroc"]]
    pooled_vals = [psf["pooled_auroc"], m95["pooled_auroc"]]

    b1 = ax1.bar(x - w, within_vals, w, color=ACCENT_GREEN, label="Within-class AUROC", zorder=3)
    b2 = ax1.bar(x, cross_vals, w, color=ACCENT_BLUE, label="Cross-class AUROC", zorder=3)
    b3 = ax1.bar(x + w, pooled_vals, w, color=ACCENT_AMBER, label="Pooled AUROC (reported)", zorder=3)
    ax1.axhline(0.50, color=MUTED, linestyle="--", linewidth=1.0, zorder=2, label="Chance (0.50)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.02,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=TEXT,
            )

    ax1.annotate(
        f"w_within={psf['w_within']:.2f}\nw_cross={psf['w_cross']:.2f}",
        xy=(0, 0.05),
        ha="center",
        fontsize=7.3,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=GRID, alpha=0.9),
    )
    ax1.annotate(
        f"w_within={m95['w_within']:.2f}\nw_cross={m95['w_cross']:.2f}",
        xy=(1, 0.05),
        ha="center",
        fontsize=7.3,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=GRID, alpha=0.9),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, color=TEXT)
    ax1.set_ylim(0.0, 1.09)
    ax1.set_ylabel("Failure-Detection AUROC", fontsize=9.8, color=TEXT)
    ax1.set_title("A. Simpson's Paradox in Epistemic MI\n(raw_prob_avg, exact Mann–Whitney U)", fontsize=10.5, pad=10, color=TEXT)
    ax1.grid(axis="y", alpha=0.6, zorder=0)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel B: Temperature-sharpening backfire (T < 1 worsens shifted NLL, T > 1 improves)
    ts = diag["temperature_shift_sensitivity"]
    seeds = [f"seed{s}" for s in range(5)]
    t_vals = [ts["per_seed"][s]["temperature"] for s in seeds]
    d_psf = [ts["per_seed"][s]["conditions"]["psf_016"]["delta_nll"] for s in seeds]
    d_ring = [ts["per_seed"][s]["conditions"]["ring_matched"]["delta_nll"] for s in seeds]

    ens = ts["ensemble_raw_logit_avg"]
    ax2.axvspan(0.45, 1.0, color=ACCENT_CORAL, alpha=0.10, zorder=0, label="Sharpening (T < 1)")
    ax2.axvspan(1.0, 1.62, color=ACCENT_GREEN, alpha=0.09, zorder=0, label="Softening (T > 1)")
    ax2.axhline(0.0, color=MUTED, linestyle="-", linewidth=1.0, zorder=1)
    ax2.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.0, zorder=1)

    ax2.scatter(t_vals, d_psf, s=68, color=ACCENT_AMBER, edgecolor=BG, linewidth=0.8, zorder=4, label="PSF 0.16\" (per seed)")
    ax2.scatter(t_vals, d_ring, s=74, marker="D", color=ACCENT_CORAL, edgecolor=BG, linewidth=0.8, zorder=4, label="Ring-Matched (per seed)")
    ax2.scatter([ens["temperature"]], [ens["conditions"]["psf_016"]["delta_nll"]], s=105, marker="*", color=TEXT, zorder=5, label="PSF 0.16\" (logit avg)")
    ax2.scatter([ens["temperature"]], [ens["conditions"]["ring_matched"]["delta_nll"]], s=115, marker="*", color=ACCENT_CORAL, edgecolor=TEXT, linewidth=0.7, zorder=5, label="Ring-Matched (logit avg)")

    for i, s in enumerate(seeds):
        ax2.annotate(f"s{i}", (t_vals[i], d_ring[i]), xytext=(5, 4 if d_ring[i] >= 0 else -11), textcoords="offset points", fontsize=7.6, color=TEXT)

    ax2.set_xlim(0.48, 1.60)
    ax2.set_xlabel("Fitted Temperature T (on temp_cal, disjoint)", fontsize=9.8, color=TEXT)
    ax2.set_ylabel("ΔNLL = NLL(T) − NLL(raw)   (↑ worse, ↓ better)", fontsize=9.5, color=TEXT)
    ax2.set_title("B. Temperature-Sharpening Backfire\n(all 3 T < 1 seeds hurt shifted NLL)", fontsize=10.5, pad=10, color=TEXT)
    ax2.grid(alpha=0.6, zorder=0)
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, ncol=2)

    fig.suptitle(
        "CAUSTIC — Two Hidden Failure Modes of Standard Uncertainty Diagnostics (Model I)",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_dir = _ROOT / "results" / "figures"
    fig.savefig(out_dir / "fig7_simpsons_and_temp_backfire.png", dpi=200, facecolor=BG)
    fig.savefig(out_dir / "fig7_simpsons_and_temp_backfire.svg", facecolor=BG)
    plt.close(fig)
    print("Wrote fig7_simpsons_and_temp_backfire.(png|svg)")


if __name__ == "__main__":
    main()
