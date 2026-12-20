# CAUSTIC — 7-Day Incremental Research & Engineering Roadmap

**Status:** Preliminary research prototype — baseline commit pending user approval.  
**Rule:** Execute **one day at a time**. Before each day's code change, Kirtan learns the mathematical foundation, reads the relevant code, solves the independent exercise, and explicitly approves proceeding. **Never backdate commits, fabricate history, or artificially split finished work.**

---

## Pre-Day 1 — Truthful Baseline Commit *(Awaiting Explicit User Approval)*
- Confirm repository hygiene: `.gitignore`, `LICENSE` (MIT), zero hardcoded `/Users/...` paths, zero secrets, zero raw third-party datasets.
- Confirm redistribution rights:
  - CAUSTIC original code (`src/`, `tests/`, `observatory/`, docs): Copyright (c) 2026 Kirtan Joshi, MIT License.
  - Architecture definition (`cnn_medium_s4`) & Shift360 design: attributed to `ML4SCI/DeepLense-AI-Scientist` (MIT License, Copyright (c) 2026 Pranath Reddy Kumbam).
  - Compact raw-logit archive (`results/logits/model1_logits.npz`) & 52 rendered cutout PNGs (`observatory/data/images/`): derived solely from Kirtan's own `DeepLenseSim` simulation runs (`v1.0.0-checkpoints`, no third-party private/restricted survey data).
- Commit message (single truthful baseline commit, **only after approval**): `chore: record caustic preliminary research prototype baseline`.

---

## Day 1 — Probability, Softmax, Entropy & Exact Logit Sanity (`metrics.py` + `calibration.py`)
- **Scientific/Engineering Improvement:** Re-derive and independently verify numerical stability, proper scoring rules (`NLL`, `Brier`), and `Logit Margin` ($z_{(1)} - z_{(2)}$) as a scale-sensitive uncertainty baseline alongside `MSP` and normalized entropy; compare `raw`, `memTS`, and `LogitAvg` directly on `id_test` vs. `psf_016`.
- **Mathematical Foundations Taught First:** Logits vs. probabilities, log-sum-exp shift invariance, Shannon entropy concavity, strictly proper scoring rules, why temperature scaling preserves argmax.
- **Independent Exercise for Kirtan:** Write `my_softmax`, `my_entropy`, and `my_nll` from scratch in a scratch script without peeking at `metrics.py`; prove argmax invariance for $T > 0$ on paper; implement `logit_margin_uncertainty` and run a synthetic test.
- **Verification & Journal:** Targeted pytest, `caustic verify`, Day 1 entry in `JOURNAL.md`.
- **Gate:** Stop and wait for Kirtan's review & approval.

---

## Day 2 — Calibration Paradox & Temperature-Scaling Diagnostics (`calibration.py` + tests)
- **Scientific/Engineering Improvement:** Build a clean, reusable **multi-bin calibration audit module** (`n_bins ∈ {5, 10, 15, 20, 30}`, equal-width `ECE`, equal-mass `AdaECE`, one-vs-rest `CW-ECE`, plus reliability-diagram data exports) and add the systematic per-seed `T < 1` vs `T > 1` NLL-shift sensitivity check as a first-class tested command.
- **Mathematical Foundations Taught First:** Definition of calibration, binning bias/variance trade-off, why aggregate `ECE` cancels under- and over-confidence, golden-section optimization in $\log T$, linear vs. log-linear ensemble pooling.
- **Independent Exercise for Kirtan:** Code 1D golden-section NLL minimization from scratch; recover synthetic `T = 3.0`; calculate by hand the `psf_016` underconfidence collision (`|0.880 - 0.726|` vs `|0.760 - 0.726|`).
- **Verification & Journal:** New calibration sensitivity tests, updated `EXPERIMENT_LOG.md` & `JOURNAL.md`, 1 honest commit representing Day 2's actual work.
- **Gate:** Stop and wait for Kirtan's review & approval.

---

## Day 3 — Conformal Prediction from First Principles (`conformal.py` + tests)
- **Scientific/Engineering Improvement:** Implement **randomized APS** (`u ~ Uniform(0,1)`, fixed recorded seed) alongside deterministic `u = 0` APS, `LAC`, and `Mondrian LAC`; add finite-sample coverage-gap diagnostic plots across $\alpha \in \{0.05, 0.10, 0.20\}$; verify exact `empty_rate` / `singleton_rate` / `full_set_rate` trade-offs.
- **Mathematical Foundations Taught First:** Exchangeability, conformal rank lemma ($\lceil (n+1)(1-\alpha) \rceil$), Sadinle `LAC` vs. Romano `APS` (`u=0` vs randomized vs `u=1` bug!), Ding `Mondrian` class-conditional coverage, why Tibshirani (2019) covariate-shift reweighting requires $Y|X$ invariance.
- **Independent Exercise for Kirtan:** Derive why `n + 1` is required; hand-compute `LAC` and `APS` sets for 3 concrete probability vectors; write a Monte Carlo simulation of 200 exchangeable splits checking empirical coverage distribution (`Beta(n+1-k, k)`).
- **Verification & Journal:** New randomized-APS + finite-sample Beta-coverage tests, Day 3 `JOURNAL.md` entry, 1 commit.
- **Gate:** Stop and wait for Kirtan's review & approval.

---

## Day 4 — Ranking Statistics, Simpson's Paradox & Multiplicity (`metrics.py` + `stats.py`)
- **Scientific/Engineering Improvement:** Integrate the exact **within-class vs. cross-class Mann–Whitney U pair decomposition** into an inspectable diagnostic CLI report + clean figure highlighting **both directions of Simpson's paradox** (`psf_016`: pooled `0.413`, within `0.633`, cross `0.363`; `mass_095`: pooled `0.890`, within `0.318`, cross `0.932`), with **Holm–Bonferroni** adjusted p-values and exact **Wilson 95% CIs**.
- **Mathematical Foundations Taught First:** Mann–Whitney U / AUROC equivalence with average-rank ties, exact pair-partition identity, Simpson's paradox in ranking metrics, Wilson score vs. Wald intervals at $k=0, n$, family-wise error rate & Holm–Bonferroni step-down, statistical non-significance $\neq$ equivalence.
- **Independent Exercise for Kirtan:** Construct a 6-point toy dataset reversing AUROC from `1.0` within-class to `< 0.5` pooled; prove the decomposition identity algebraically; hand-adjust 4 p-values using Holm–Bonferroni.
- **Verification & Journal:** Decomposition + multiplicity tests, new Simpson's paradox diagnostic figure, Day 4 `JOURNAL.md`, 1 commit.
- **Gate:** Stop and wait for Kirtan's review & approval.

---

## Day 5 — Selective Prediction, Class Rejection Fairness & Paired Instability
- **Scientific/Engineering Improvement:** Add **class-stratified risk–coverage diagnostics** (comparing rejection rates and selective accuracy *within* `no_sub`, `cdm`, `axion`) and **paired transition statistical tests** (McNemar-style paired `C→I` vs `I→C` cluster-bootstrap CIs on asymmetry index!) plus **abstention failure taxonomy** (random vs. unanimous vs. class-biased rejection).
- **Mathematical Foundations Taught First:** Risk–coverage curves, AURC vs. Oracle AURC vs. E-AURC, tie-block risk averaging, paired experimental design variance reduction, McNemar's test logic for correlated binary outcomes, fairness/bias of ID abstention thresholds under shift.
- **Independent Exercise for Kirtan:** Implement `risk_coverage_curve` from scratch including tie averaging; verify `E-AURC = 0` for an oracle score and flat risk for a constant score; verify `(I→C - C→I)/300 == acc_shifted - acc_nominal` on all 10 shifts.
- **Verification & Journal:** Paired asymmetry + class-rejection tests, Day 5 `JOURNAL.md`, 1 commit.
- **Gate:** Stop and wait for Kirtan's review & approval.

---

## Day 6 — Controlled Scientific Hygiene & Independent Code Review
- **Scientific/Engineering Improvement:** Clean up CLI ergonomics, tighten input validation & schema checks across every JSON/CSV output, run a **fresh-environment stranger reproduction test** (no PyTorch/`dlens`, zero local paths), remove any dead prototype code, and ensure `RESEARCH_REPORT.md` distinguishes **pre-specified** vs. **exploratory** analyses and avoids overclaimed causal wording.
- **Foundations Taught First:** Reproducible research software engineering, schema contracts, mutation testing (breaking 3 invariants intentionally to confirm tests fail), difference between *code correctness* and *scientific validity*.
- **Independent Exercise for Kirtan:** Deliberately introduce 3 bugs in a temporary copy (drop `n+1` in CP quantile, leak `bench_labels` into `temp_cal`, invert `uncertainty` sign) and confirm `pytest` / `caustic verify` catches every single one.
- **Verification & Journal:** Mutation-check log, clean stranger-venv log, Day 6 `JOURNAL.md`, 1 commit.
- **Gate:** Stop and wait for Kirtan's review & approval.

---

## Day 7 — Observatory Alignment, Oral Defense & Release Readiness
- **Scientific/Engineering Improvement:** Update the offline **Observatory** views to surface the new Day 2–5 diagnostics (multi-bin ECE sensitivity, randomized APS comparison, Simpson's paradox decomposition view, paired asymmetry CIs), visually audit all figures & tabs, run a **live mock oral examination** with Kirtan across all 10 curriculum topics, and finalize `RELEASE_CHECKLIST.md` (`v0.1.0`) — **without pushing until explicitly approved**.
- **Foundations Taught First:** Scientific communication, honesty about limitations, figure legibility & accessible obsidian-graphite-amber visual design, defending work under sceptical reviewer grilling.
- **Independent Exercise for Kirtan:** Complete the 15-question oral exam from `STUDY_GUIDE.md` aloud with zero notes; write the final 1-paragraph abstract & limitation statement in Kirtan's own words.
- **Verification & Journal:** Final test/verify/visual audit, Day 7 `JOURNAL.md`, final `v0.1.0` readiness checklist.
- **Gate:** Stop — Kirtan decides whether to publish publicly to GitHub and whether to plan a *separate* Phase 2 (e.g., cross-architecture study).
