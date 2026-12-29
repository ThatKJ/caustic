# CAUSTIC

**Understanding where scientific machine learning uncertainty breaks.**

[![CI](https://github.com/ThatKJ/caustic/actions/workflows/ci.yml/badge.svg)](https://github.com/ThatKJ/caustic/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.1.0-D99B38.svg)](https://github.com/ThatKJ/caustic/releases/tag/v0.1.0)
[![Live Observatory](https://img.shields.io/badge/Live%20Observatory-GitHub%20Pages-8BA89E.svg)](https://thatkj.github.io/caustic/)
[![License: MIT](https://img.shields.io/badge/License-MIT-9095A2.svg)](LICENSE)
[![Zero PyTorch](https://img.shields.io/badge/Verify-Pure%20NumPy%20(no%20PyTorch)-9095A2.svg)](REPRODUCIBILITY.md)

**Explore interactively:** **[Live CAUSTIC Observatory →](https://thatkj.github.io/caustic/)** *(offline static explorer — zero external tracking, zero cloning needed)*

> **Naming note:** **CAUSTIC** (singular) is an independent calibration, conformal-validity, and shift-audit study. It is unrelated to [`Ciela-Institute/caustics`](https://github.com/Ciela-Institute/caustics) (plural), the differentiable PyTorch strong-lensing simulator.

---

## 60-Second Overview

When a strong gravitational-lensing classifier (`no_sub`, `cdm`, `axion`) faces blurrier optics, higher sky noise, or shifted host mass, its accuracy drops. **CAUSTIC asks one question:**

> *Do the model's own confidence and uncertainty scores warn us when it is about to fail — or do those warning systems break silently too?*

- **Zero retraining, zero leakage:** Reuses the five frozen `#360` `cnn_medium_s4` checkpoints (`dropout=0.0`) and `radial_baseline.npz` read-only from [`v1.0.0-checkpoints`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints), evaluated on a **strictly disjoint 5-way split** with **0 SHA-256, filename, or RNG seed overlap**:
  - `train_1800` (`1,800` frozen training) · `temp_cal` (`1,200` temperature fit) · `cp_cal` (`1,200` conformal/abstention thresholds) · `id_test` (`1,200` exchangeable in-distribution reference) · `benchmark_11cond` (`3,300` image instances / `3,200` unique SHA-256: `100` paired source groups × `3` classes × `11` conditions).
- **Instant verification (no PyTorch or `dlens` needed):** `results/logits/model1_logits.npz` stores exact `float64` raw logits, so CI and any reader can reproduce **`42/42` tests** and **`91/91` saved checks (`max_abs_diff = 0.0`)** in seconds on CPU.

### Pooling-Scheme Key *(so every number maps cleanly to its source file)*

Different pooling rules produce slightly different probabilities, so every table labels its exact source:

| Tag | Definition | Source File |
|---|---|---|
| **`memTS`** | Per-seed temperature scaling on `temp_cal`, then probability average (primary report) | `results/metrics/caustic_results.json` |
| **`raw_prob_avg`** | Uncalibrated probabilities averaged across the 5 seeds | `results/metrics/caustic_diagnostics_v1.json` |
| **`raw_logit_avg`** | Uncalibrated raw logits averaged across the 5 seeds | `results/metrics/caustic_diagnostics_v1.json`, `day1_logit_margin_benchmark.json` |

---

## Four Headline Findings

### 1. Conformal coverage holds on `id_test`, then collapses by class under shift
At target coverage `90%` (`α = 0.10`), marginal numbers hide catastrophic single-class blind spots. All shifted classes have `n = 100` (exact Wilson 95% CIs shown for `LAC` under `raw_prob_avg` in `caustic_diagnostics_v1.json`; `memTS` primary values are in [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md)):

| Condition | `memTS` `LAC` marginal (`worst class`) | `raw_prob_avg` `LAC` marginal `[95% Wilson]` | `raw_prob_avg` worst class `[95% Wilson]` | `APS u=0` empty rate |
|---|---:|---|---|---:|
| `id_test` (`n=1,200`, `400`/cls) | `90.2%` *(nominal)* | `90.1%` `[88.3%, 91.6%]` | `cdm 83.3%` `[79.3%, 86.6%]` | `0.0%` |
| `psf_016` (`n=300`, `100`/cls) | `81.0%` (`axion 46.0%`) | `82.0%` `[77.3%, 85.9%]` | `axion 48.0%` `[38.5%, 57.7%]` | `0.0%` |
| `bkg_002` (`n=300`, `100`/cls) | `65.3%` (`cdm 1.0%`) | `65.3%` `[59.8%, 70.5%]` | **`cdm 1.0%` `[0.2%, 5.4%]`** | `0.0%` |
| `mass_105` (`n=300`, `100`/cls) | `54.0%` (`no_sub 0.0%`) | `54.0%` `[48.3%, 59.6%]` | **`no_sub 0.0%` `[0.0%, 3.7%]`** | `0.0%` |
| `ring_matched` (`n=300`, `100`/cls) | `36.7%` (`axion 0.0%`) | `36.7%` `[31.4%, 42.3%]` | **`axion 0.0%` `[0.0%, 3.7%]`** | `0.0%` |

*Note on `APS` boundary:* Deterministic `u = 0` (`cumsum_p - sorted_p`, Romano et al. 2020) guarantees `0.0%` empty sets across every condition; randomized APS (`aps_rand`) uses **strictly independent deterministic seeds** for calibration vs. each evaluation split (`randomize_seed_cal=0`, distinct `eval_seed` recorded per split).

![Conformal coverage collapse by class under distribution shift](results/figures/fig2_conformal_collapse.png)

### 2. The ECE Illusion & `T < 1` Temperature-Sharpening Backfire *(Negative Result)*
- **ECE Illusion (`memTS`):** Under `psf_016`, ensemble accuracy falls `-12.0 pp` (`88.0% → 76.0%`) and `NLL` worsens (`0.420 → 0.589`), yet top-label `ECE` drops (`0.154 → 0.031` at 10 bins, confirmed across `n_bins ∈ {5, 10, 15, 20, 30}`) solely because degraded accuracy collides with an underconfident ensemble (`mean_conf = 0.726`). `CW-ECE` and `Brier` (`0.238 → 0.342`) catch the degradation properly.
- **Temperature-sharpening backfire (`raw_logit_avg` & per-seed):** Fitting `T` strictly on `temp_cal` improves `id_test` calibration (`T = 0.6603`: `NLL 0.341 → 0.302`, `ECE 0.076 → 0.030`), yet **worsens `NLL` on every major shift** (`psf_016`: `+0.083`, `bkg_002`: `+0.478`, `bkg_003`: `+0.525`, `ring_matched`: `+0.825`). Across the 5 individual seeds, **all 3 sharpening seeds (`T < 1`: `s0, s2, s4`) worsen shifted `NLL`, and both softening seeds (`T > 1`: `s1, s3`) improve it**. On `radial_baseline` (`T = 0.1836`), `bkg_003` `NLL` spikes to **`17.89`**.

![Calibration paradox across shifts](results/figures/fig3_calibration_paradox.png)

### 3. Exact Simpson's Paradox in Epistemic MI & Negative Logit-Margin Result
- **Epistemic MI reverses direction across classes:** Exact Mann–Whitney `U` decomposition (`identity_error ≤ 1.1e-16`) proves pooled AUROC is dominated by cross-class pairs (`w_cross = 0.82–0.94`):
  - `psf_016` (`raw_prob_avg`): pooled **`0.430`** (`memTS`: `0.413 [0.347, 0.480]`) = `0.178 × 0.659 (within) + 0.822 × 0.381 (cross)` — within-class MI stays informative while cross-class imbalance pulls pooled AUROC below `0.50`.
  - `mass_095` (`raw_prob_avg`): pooled **`0.889`** = `0.065 × 0.302 (within) + 0.935 × 0.930 (cross)` — the exact *opposite* illusion!
- **Negative raw logit margin (`scripts/day1_logit_margin_benchmark.py`):** `-(z_(1) - z_(2))` wins `0/11` conditions and loses significantly to `MSP` on `5/11` under `raw_logit_avg` (`p_holm = 0.0110`; worst on `mass_1025`: `0.729` vs. `MSP` `0.814` and Entropy `0.910`), while preserving exact single-model `T`-invariance (`0.00e+00`).

![Simpson's paradox in epistemic MI and temperature-sharpening backfire](results/figures/fig7_simpsons_and_temp_backfire.png)

### 4. Paired instability hides flips and unanimous high-confidence errors
- `noise_redraw`: ensemble accuracy shifts only `-2.0 pp` (`0.880 → 0.860`), yet **`12.3%`** of predictions flip under `raw_prob_avg` (`21 C→I`, `15 I→C`, accounting error `1.7e-17`; `memTS`: `11.7%`, `20/14`).
- `mass_095` (`memTS`): **`52 / 300`** unanimous 5-seed `≥80%`-confident errors (`42 cdm`, `10 axion`); `bkg_002`: **`20 / 300`** (all `cdm`).

![Paired transition asymmetry across conditions](results/figures/fig5_paired_transitions.png)

---

## Independent Audit Highlights ([`CAUSTIC_AUDIT.md`](CAUSTIC_AUDIT.md))

Before publication, an independent 14-check hostile audit caught and fixed:
1. **`BUG-1` (APS empty sets):** An early draft used `cumsum_p <= qhat` (emitting `46%` empty sets on `mass_095`), fixed to Romano et al. (2020) `u = 0` (`cumsum_p - sorted_p`), giving `0.0%` empty sets everywhere.
2. **Independent `aps_rand` seeds:** Fixed `conformal_alpha_sweep()` so calibration and each evaluation split draw independent deterministic `u` streams (never reusing the calibration RNG stream on `id_test`).
3. **Simpson's paradox & Holm–Bonferroni correction** on epistemic MI claims, exact `k=0`/`k=n` Wilson boundaries, and zero-PyTorch stranger-venv verification.

---

## Verify Everything in 10 Seconds

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v                        # 42/42 unit, Monte Carlo CP, & integrity tests
caustic verify                   # 91/91 exact checks, max_abs_diff = 0.0
python scripts/run_diagnostics.py
```

Open the interactive **Observatory** live at **[thatkj.github.io/caustic](https://thatkj.github.io/caustic/)** (or locally):

```bash
open observatory/index.html
```

---

## Repository Map

| Path | Contents |
|---|---|
| `src/caustic/` | Pure-NumPy core: `provenance.py`, `metrics.py`, `calibration.py`, `conformal.py`, `diagnostics.py`, `stats.py`, `pipeline.py`, `figures.py`, `cli.py`, plus optional read-only `inference.py` |
| `scripts/` | `day1_logit_margin_benchmark.py`, `run_diagnostics.py`, `make_fig7.py` |
| `results/logits/` | Exact `float64` raw logits archive (`model1_logits.npz`) for PyTorch-free reproduction |
| `results/metrics/` | `caustic_results.json`, `caustic_diagnostics_v1.json`, `day1_logit_margin_benchmark.json`, CSV tables |
| `results/figures/` | 7 publication-grade dark-obsidian figures (`.png` + `.svg`) |
| `observatory/` | Offline static results explorer (zero external requests) |
| `tests/` | 42 offline tests covering splits, metrics, conformal validity (incl. 200-trial MC check), Simpson's paradox, and artifact integrity |
| Docs | [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) · [`METHODOLOGY.md`](METHODOLOGY.md) · [`CAUSTIC_AUDIT.md`](CAUSTIC_AUDIT.md) · [`RELATED_WORK.md`](RELATED_WORK.md) · [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`LIMITATIONS.md`](LIMITATIONS.md) |

---

## What This Does NOT Claim

- Simulated `DeepLenseSim` **Model I only** (`100` paired source groups, single `train_1800` split, single `cnn_medium_s4` architecture with `dropout=0.0`, circular truncated Gaussian PSF, zero-clipped uncorrelated sky noise). **No claims about real Euclid, Rubin/LSST, HST, or Roman pipelines.**
- Split conformal coverage guarantees hold **only under exchangeability**, never unconditionally under distribution shift.
- CAUSTIC is an independent study reusing `#360` checkpoints read-only; upstream `ML4SCI/DeepLense-AI-Scientist` repositories were not modified.

## License & Attribution

- Original CAUSTIC code, diagnostics, figures, Observatory, and reports: **MIT License** (Copyright (c) 2026 Kirtan Joshi).
- Model architecture (`cnn_medium_s4`) and Shift360 benchmark design: attributed to `ML4SCI/DeepLense-AI-Scientist` (MIT License) and checkpoints released at [`ThatKJ/deeplense-robustness-research` `v1.0.0-checkpoints`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints).
