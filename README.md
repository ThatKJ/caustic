# CAUSTIC

**Understanding where scientific machine learning breaks.**

Independent scientific machine learning research framework investigating when strong gravitational-lensing dark-matter classifiers become unreliable under controlled physical and observational distribution shifts — and whether inference-time uncertainty signals calibrated strictly on independent nominal data can detect those failures.

> **Naming note:** **CAUSTIC** (singular) is a reliability, calibration, conformal-validity, and shift-audit framework. It is unrelated to [`Ciela-Institute/caustics`](https://github.com/Ciela-Institute/caustics) (plural), the differentiable PyTorch strong-lensing simulator.

---

## Scientific Question

> *When a strong-lensing classifier degrades under controlled physical (`mass_*`, `ring_matched`) and observational (`noise_redraw`, `psf_*`, `bkg_*`) distribution shifts, can inference-time uncertainty signals calibrated strictly on disjoint nominal data detect failures and suppress silent high-confidence errors — or do systematic shifts produce class-asymmetric, unanimous failures that defeat calibration, conformal coverage, and selective abstention?*

## Headline Verified Findings (Model I · 11 Conditions · 5 Seeds)

All metrics are computed from exact `float64` raw logits extracted read-only from frozen `cnn_medium_s4` checkpoints (`seeds 0..4`, trained on `train_1800`) and `radial_baseline.npz`, with **zero SHA-256 or filename overlap** across 5 disjoint partitions: `train_1800` (`1,800`), `temp_cal` (`1,200`), `cp_cal` (`1,200`), `id_test` (`1,200`), and `benchmark_11cond` (`3,300` image instances / `3,200` unique SHA-256 from `300` unique paired sources × `11` conditions) — **`6,900` non-training image instances (`8,700` total including training; `8,600` unique SHA-256; `3,900` non-training sources)**.

1. **Conformal validity holds on exchangeable data, then collapses asymmetrically.**
   At $\alpha = 0.10$ (`90%` target), Split Conformal `LAC` achieves **`90.2%`** marginal coverage on unseen exchangeable `id_test` (`n=1,200`; fixed non-empty `APS`: **`89.8%`**, `0%` empty; `Mondrian LAC`: **`89.6%`**). Under shift, marginal coverage masks severe class blind spots:
   - `psf_012`: marginal `90.7%`, `axion` `76.0%`.
   - `psf_016`: marginal `81.0%`, `axion` `46.0%` (`no_sub`: `100.0%`, `cdm`: `97.0%`).
   - `bkg_002`: marginal `65.3%`, **`cdm` `1.0%` (`1/100` covered!)** (`APS` marginal `66.0%`, `worst 3.0%`).
   - `mass_105`: marginal `54.0%`, **`no_sub` `0.0%` (`0/100` covered!)**.
   - `ring_matched`: marginal `36.7%`, **`axion` `0.0%`**, `cdm` `10.0%`, `no_sub` `100.0%`.

2. **The ECE Illusion & Nominal Temperature-Sharpening Backfire *(Negative Result)*.**
   - Ensemble averaging pulls nominal probabilities toward uniform (`mean_conf = 0.726` vs `acc = 0.880`, raw `ECE = 0.154`). Under `psf_016`, accuracy falls `-12.0 pp` (`88.0% → 76.0%`) and `NLL` worsens (`0.420 → 0.589`), yet top-label `ECE` and `AdaECE` *appear to improve* across `n_bins ∈ {5, 10, 15, 20, 30}` (`ECE 0.154 → 0.031` at 10 bins), while **`CW-ECE` rises (`+0.039` to `+0.064`)** and `Brier` worsens (`0.238 → 0.342`).
   - *Post-hoc Phase 2 ablation:* Fitting post-ensemble temperature scaling (`T_ens = 0.5524` on `temp_cal`) slashes `id_test` `ECE` by **8.7×** (`0.127 → 0.015`, `NLL: 0.404 → 0.331`) — **but worsens NLL on every major shift** (`psf_016`: `0.589 → 0.682`; `bkg_002`: `1.086 → 1.667`; `ring_matched`: `1.663 → 2.612`). Replicated across all 4 pooling schemes and per-seed: **all 3 `T < 1` seeds worsen shifted NLL; both `T > 1` seeds improve it.**
   - The same backfire hits `radial_baseline` (`T = 0.1836`): `id_test` `ECE` drops `0.331 → 0.024`, while `bkg_003` `NLL` explodes to **`17.89`** (`200/200` errors at `conf ≥ 0.80`).

3. **Simpson's Paradox in Pooled Epistemic Mutual Information *(Negative Result)*.**
   On `psf_016`, pooled ensemble `MI` scores **`0.413` `[0.347, 0.480]`** failure-detection AUROC (statistically below `0.50`; `MI − MSP = −0.317 [−0.397, −0.235]`). **However, within-class MI stays higher on errors** (`cdm: 0.185 vs 0.133`; `axion: 0.087 vs 0.065`): pooled AUROC flips below chance because `no_sub` has high inter-seed disagreement (`0.126`) with `0/100` errors while `axion` accounts for `64/72` errors with lower disagreement (`0.079`). Across all 11 conditions, `MI` is significantly *worse* than `MSP` on 7/11 and **statistically indistinguishable on 4/11** (`mass_0975`: `+0.044 [−0.007, +0.098]`; `mass_1025`: `+0.042 [−0.004, +0.091]`).

4. **Paired instability exposes hidden flips and unanimous silent errors.**
   - `noise_redraw`: `-2.0 pp` ensemble accuracy delta (`0.880 → 0.860`), yet **`11.7%` paired flips** (`20 C→I`, `14 I→C`, asymmetry `+0.18`).
   - `bkg_002`: **`39` newly induced high-confidence errors** (`C→I` with `conf ≥ 0.80`) and **`20` unanimous 5-seed `≥ 0.80` errors** (all `cdm`).
   - `mass_095`: **`52 / 300` unanimous 5-seed `≥ 0.80` errors** (`42 cdm`, `10 axion`, asymmetry `+0.99`).

## Repository Structure

```
caustic/
├── configs/model1_shift_audit.yaml   # Reproducible experiment config & seeds
├── src/caustic/
│   ├── provenance.py                 # SHA-256 verification & 5-way disjoint splits
│   ├── inference.py                  # Read-only raw-logit extractor (CNN seeds + radial ridge)
│   ├── metrics.py                    # Pure-NumPy calibration, AUROC, AURC, paired transitions
│   ├── calibration.py                # Temperature scaling, logit margin & ensemble MI decomposition
│   ├── conformal.py                  # From-scratch Split CP (LAC, APS, Mondrian LAC)
│   ├── diagnostics.py                # Multi-bin ECE, T-shift, CP sweeps, MW decomp, fairness & paired checks
│   ├── stats.py                      # Paired cluster bootstrap (100 groups) & Student-t CIs
│   ├── pipeline.py                   # Deterministic runner + independent recalculation check
│   ├── figures.py                    # 6 publication-grade PNG/SVG figures
│   └── cli.py                        # `caustic extract|run|verify|figures`
├── scripts/                          # Standalone Day 1 logit-margin & Days 2-5 diagnostics runners
├── tests/                            # 40 unit, diagnostic & artifact-integrity tests
├── results/                          # Manifests, compact logits (.npz), JSON/CSV metrics, figures
├── observatory/                      # Minimalist dark-obsidian static results explorer
├── RESEARCH_REPORT.md                # Full scientific report with CIs and negative results
├── METHODOLOGY.md                    # Formal mathematical definitions & split protocol
├── RELATED_WORK.md                   # Literature audit & LensShift-UQ comparison
├── STUDY_GUIDE.md                    # First-principles learning & interview defense guide
├── REPRODUCIBILITY.md                # Exact commands, seeds, and hashes
├── LIMITATIONS.md                    # Honest scope boundaries & failure modes
└── EXPERIMENT_LOG.md                 # Timestamped verification & decision ledger
```

## Extended Diagnostics (v0.1 Additions)

- **Raw logit margin baseline (`scripts/day1_logit_margin_benchmark.py`, `results/metrics/day1_logit_margin_benchmark.json`):** Negative raw logit margin `-(z_(1) - z_(2))` wins `0/11` conditions and loses significantly to `MSP` on `5/11` under `raw_logit_avg` (`p_holm = 0.0110`; worst on `mass_1025`: `0.729` vs. `MSP` `0.814` and Entropy `0.910`), while preserving exact single-model `T`-invariance (`0.00e+00`).
- **Consolidated diagnostics (`src/caustic/diagnostics.py`, `scripts/run_diagnostics.py`, `results/metrics/caustic_diagnostics_v1.json`):**
  - Multi-bin calibration (`n_bins ∈ {5, 10, 15, 20, 30}`: `ECE`, `AdaECE`, `CW-ECE`, `Brier`, `NLL`).
  - Temperature-scaling shift sensitivity (`raw_logit_avg`, `radial_baseline`, and all 5 seeds: all 3 `T < 1` seeds worsen `psf_016` and `ring_matched` NLL; both `T > 1` seeds improve both).
  - Split conformal `α ∈ {0.05, 0.10, 0.20}` sweep comparing `LAC`, `APS (u=0)` (`0.0%` empty sets), randomized `APS` (`seed=0`), and `Mondrian LAC`.
  - Exact Mann–Whitney `U` within- vs. cross-class decomposition confirming both directions of Simpson's paradox (`identity_error ≤ 1.1e-16`), plus Wilson score CIs and Holm–Bonferroni step-down.
  - Class-stratified abstention fairness at the `cp_cal` 90%-coverage threshold and exact paired transition accounting (`accounting_error ≤ 1.7e-17`).

## Quick Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
caustic verify
pytest -v
python scripts/run_diagnostics.py
```

To open the **CAUSTIC Observatory** locally:

```bash
open observatory/index.html
```

*(Full extraction, evaluation, and figure generation steps are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).)*

## Limitations

All results derive from the simulated `DeepLenseSim` Model I benchmark (`100` paired source groups per condition, single `train_1800` split, single `cnn_medium_s4` architecture with `dropout=0.0`, truncated Gaussian PSF, zero-clipped uncorrelated sky noise). Do **not** extrapolate these findings as performance claims for real Euclid, Rubin/LSST, HST, or Roman survey pipelines. Split conformal coverage guarantees apply **only** under exchangeability, never unconditionally under distribution shift. See [LIMITATIONS.md](LIMITATIONS.md).

## Research Provenance

- Reuses frozen checkpoints from [`ThatKJ/deeplense-robustness-research` `v1.0.0-checkpoints`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints) (archive SHA-256 `cc42ac2b...`) developed during ML4SCI `DeepLense-AI-Scientist` `#360`.
- Upstream ML4SCI repositories were **not** modified; all CAUSTIC analysis, calibration, conformal, selective-prediction, and Observatory code runs independently in this repository.
