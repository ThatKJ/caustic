# CAUSTIC — Hostile Independent Scientific Audit (`CAUSTIC_AUDIT.md`)

**Audit Date:** 2026-12-21  
**Auditor Role:** Sceptical Senior ML4SCI / Scientific ML Reviewer  
**Scope:** Full independent audit of dataset counts, source-group independence, leakage, conformal prediction math, ensemble temperature scaling, AUROC uncertainty & confounding, ECE binning robustness, paired vs. independent baselines, per-seed consistency, post-hoc choices, fresh-environment reproduction, citations, visual outputs, and differentiation from prior DeepLense work.

---

## Executive Verdict

> **Publication-Readiness Verdict: CONDITIONAL PASS (Local Portfolio & Technical Report Ready — Public Release Held Pending User Review).**
>
> The hostile audit caught **one real implementation bug** (APS empty-set exclusion rule — **fixed and verified**), **one major causal misinterpretation** (Simpson's paradox behind pooled `MI = 0.413` on `psf_016` — **diagnosed and corrected**), **one statistical overclaim** (`MI` "wins" over `MSP` on `mass_0975`/`mass_1025` have 95% CIs spanning zero — **downgraded**), **one count ambiguity** (`6,900` vs `8,700` total instances — **reconciled**), **one post-hoc ablation** (`ensemble_post_ts` added after Phase 1 — **explicitly labeled**), and **two figure layout collisions** (`fig1`, `fig4` — **fixed and visually verified**).
>
> Once corrected, **the core scientific findings survive hostile scrutiny**: class-conditional conformal collapse, the `ECE` illusion (robust across `n_bins ∈ {5..30}` & `AdaECE`, caught by `CW-ECE` and `NLL`), nominal `T < 1` sharpening backfire (replicated across ALL 3 `T < 1` seeds vs ALL 2 `T > 1` seeds and ALL 4 ensemble pooling schemes), paired transition asymmetry, and unanimous 5-seed high-confidence errors.

---

## 1. Confirmed Findings (Survived Hostile Testing)

1. **Class-conditional Split Conformal collapse under shift (All 5/5 seeds agree):**
   - Exchangeable `id_test` (`n=1,200`, `α=0.10`): `LAC = 0.9017`, `APS = 0.8983` (fixed, `0%` empty), `Mondrian LAC = 0.8958`.
   - `psf_016` (`axion` `LAC@90`): ensemble `0.460` (marginal `0.810`); per-seed `[0.65, 0.73, 0.68, 0.83, 0.24]` (**5/5 < 0.90**).
   - `bkg_002` (`cdm` `LAC@90`): ensemble `0.010` (marginal `0.653`); per-seed `[0.02, 0.25, 0.11, 0.00, 0.03]` (**5/5 collapse**).
   - `mass_105` (`no_sub` `LAC@90`): ensemble `0.000` (marginal `0.540`); per-seed `[0.00, 0.00, 0.01, 0.07, 0.00]` (**5/5 collapse**).
   - `ring_matched` (`axion` `LAC@90`): ensemble `0.000` (marginal `0.367`); per-seed `[0.00, 0.29, 0.09, 0.00, 0.03]` (**5/5 collapse**).
2. **The `ECE` Illusion on the underconfident ensemble is robust across binning choices:**
   - Across `n_bins ∈ {5, 10, 15, 20, 30}`, BOTH equal-width `ECE` and equal-mass `AdaECE` **decrease** from `nominal → psf_016` on `ensemble_raw` (`-0.067` to `-0.123`) and `ensemble_ts` (`-0.075` to `-0.121`), while **accuracy falls `-12.0 pp`**, **`NLL` rises (`0.420 → 0.589`)**, **`Brier` rises (`0.230 → 0.342`)**, and **`CW-ECE` rises (`+0.039` to `+0.064`)** across every bin count!
   - *Important qualification:* Single-seed raw `ECE` *increased* on 3/5 seeds (`[+0.033, +0.145, -0.039, -0.046, +0.147]`), confirming this illusion is specific to the **underconfident averaged ensemble**.
3. **Nominal temperature sharpening (`T < 1`) systematically backfires OOD — mechanism proven per-seed AND across pooling orders:**
   - **Per-seed `NLL` delta (`TS − raw`; negative = improved, positive = worsened):**
     - `seed 0` (`T=0.871 < 1`): `id -0.005`, `psf_016 +0.023`, `bkg_002 +0.196`, `mass_095 +0.364`, `ring +0.360`
     - `seed 2` (`T=0.607 < 1`): `id -0.055`, `psf_016 +0.045`, `bkg_002 +0.351`, `mass_095 +0.560`, `ring +0.492`
     - `seed 4` (`T=0.862 < 1`): `id -0.007`, `psf_016 +0.078`, `bkg_002 +0.161`, `mass_095 +0.244`, `ring +0.210`
     - `seed 1` (`T=1.414 > 1`): `id -0.024`, `psf_016 -0.100`, `bkg_002 -0.163`, `mass_095 -0.280`, `ring -0.229`
     - `seed 3` (`T=1.479 > 1`): `id -0.029`, `psf_016 -0.037`, `bkg_002 -0.465`, `mass_095 -1.147`, `ring -1.152`
   - **ALL 3 sharpening seeds (`T < 1`) worsen NLL on every shift; ALL 2 softening seeds (`T > 1`) improve NLL on every shift!**
   - **Across all 4 ensemble aggregation orders** (all fitted strictly on `temp_cal`), sharpening (`T < 1`) yields the exact same qualitative OOD backfire:
     - `memTS → pAvg → T=0.55`: `id NLL 0.331` → `bkg 1.667`, `mass_095 2.708`, `ring 2.612`
     - `raw → pAvg → T=0.53`: `id NLL 0.336` → `bkg 1.712`, `mass_095 2.717`, `ring 2.641`
     - `rawLogitAvg → T=0.66`: `id NLL 0.302` → `bkg 1.655`, `mass_095 2.920`, `ring 2.785` *(stronger ID NLL than linear probability pooling!)*
     - `memTSLogitAvg → T=0.68`: `id NLL 0.307` → `bkg 1.634`, `mass_095 2.838`, `ring 2.708`
4. **Full fresh-environment reproduction passed:**
   - Isolated Python `3.12` venv containing **NO PyTorch and NO `dlens`** installed `caustic-sciml[dev]`, passed **`91/91` `caustic verify` (`max_abs_diff = 0.0`)**, passed **`29/29` pytest**, and reproduced **byte-identical `caustic_results.json`** (excluding `generated_utc`).
   - *Honest distinction:* This proves **independent metric & analysis reproduction** from saved raw logits (`model1_logits.npz`). Full end-to-end **training + simulation reproduction** from raw `DeepLenseSim` seeds was NOT rerun here (frozen Shift360 checkpoints reused read-only).

---

## 2. Identified Bugs & Fixes Applied

| ID | Severity | Finding | Fix Applied | Verification |
|---|---|---|---|---|
| **BUG-1** | **High** | **`aps_nonconformity_scores()` emitted 46.0% empty sets on `mass_095` and 22.0% on `bkg_002`** because `cumsum_p <= qhat` excluded the top-1 class whenever `p_top1 > qhat` (`0.946`), artificially crashing `APS` coverage (`0.120` on `mass_095`, `0.493` on `bkg_002`). | Switched deterministic non-randomized APS (`randomize=False`) to standard Romano et al. (2020) `u = 0` boundary convention (`cumsum_p - sorted_p`), identically applied at calibration and prediction time. Added regression test `test_aps_never_emits_empty_sets_even_when_hyperconfident_wrong`. | **`empty_rate == 0.000`** across `id_test` and all 11 shifts; `mass_095` APS corrected `0.120 → 0.440`, `bkg_002` `0.493 → 0.660`, `id_test` `0.8983`; `29/29` tests pass. |
| **VIS-1** | Medium | `fig1_reliability_atlas.png` `suptitle` overlapped the gray subtitle text. | Increased `y=1.075` and `pad=30`. | Visually re-inspected PNG — zero overlap. |
| **VIS-2** | Medium | `fig4_selective_prediction.png` Panel A legend overlapped the `Ring-Matched` curves. | Moved Panel A legend cleanly above the plot (`bbox_to_anchor=(0.0, 1.01)`, `pad=44`). | Visually re-inspected PNG — zero overlap. |
| **VIS-3** | Minor | Observatory header showed stray `/` separator; Reliability Diagram (Tab 3) & Risk–Coverage Curve (Tab 4) lacked numeric x-axis tick labels. | Replaced `/` with `·`, added numeric x-ticks to both SVGs, updated UI findings text for Simpson's paradox. | `node --check app.js` OK; all 6 tabs verified live with 0 console errors & 0 broken images. |

---

## 3. Findings Requiring Qualification & Corrected Numerical Claims

### A. Major Causal Re-interpretation: Simpson's Paradox Behind `MI = 0.413` on `psf_016`
- **Statistical check (Check 6):** Pooled `MI` failure-detection AUROC on `psf_016` (`ensemble_ts`, `n_err = 72`) is **`0.413` with 95% group-bootstrap CI `[0.347, 0.480]`** (statistically *below* `0.50`, and `MI − MSP = −0.317 [−0.397, −0.235]`). Raw uncalibrated ensemble gives `0.430`.
- **HOWEVER — within-class `MI` is NOT inverted!**
  - `no_sub`: `0 / 100` errors, mean MI on correct = **`0.1262`**
  - `cdm`: `8 / 100` errors, mean MI on error = **`0.1846`** vs correct **`0.1326`** (*higher on errors!*)
  - `axion`: `64 / 100` errors, mean MI on error = **`0.0866`** vs correct **`0.0653`** (*higher on errors!*)
- **Corrected explanation:** Pooled `MI` falls below chance due to **cross-class Simpson's paradox** — `no_sub` exhibits elevated seed disagreement (`seed 1` disagrees with others) despite zero errors, while `axion` accounts for `64/72` (`89%`) of all `psf_016` errors with lower inter-seed disagreement. **Previous wording ("MI fails because errors have lower MI") was causally imprecise and has been corrected.**

### B. Downgraded Claim: `MI` Does NOT Statistically Beat `MSP` on ANY Condition
Paired 100-group cluster bootstrap 95% CIs for **`MI − MSP` failure-detection AUROC**:
- `nominal`: `−0.232 [−0.327, −0.150]` (**MI significantly worse**)
- `noise_redraw`: `−0.230 [−0.304, −0.153]` (**MI significantly worse**)
- `psf_012`: `−0.255 [−0.369, −0.136]` (**MI significantly worse**)
- `psf_016`: `−0.317 [−0.397, −0.235]` (**MI significantly worse**)
- `bkg_002`: `−0.111 [−0.139, −0.082]` (**MI significantly worse**)
- `bkg_003`: `−0.104 [−0.135, −0.072]` (**MI significantly worse**)
- `mass_105`: `−0.149 [−0.197, −0.101]` (**MI significantly worse**)
- `mass_0975`: `+0.044 [−0.007, +0.098]` (**NOT significant — CI spans 0**)
- `mass_1025`: `+0.042 [−0.004, +0.091]` (**NOT significant — CI spans 0**)
- `mass_095`: `+0.002 [−0.014, +0.019]` (**tie**)
- `ring_matched`: `−0.015 [−0.045, +0.015]` (**tie near random**)

**Corrected conclusion:** Earlier wording claiming "`MI` beats `MSP` under `mass_0975`/`mass_1025`" was based on point estimates and is **withdrawn**. Across all 11 conditions, `MI` is significantly *worse* than `MSP` on 7/11 and statistically indistinguishable on 4/11.

### C. Exact Dataset Count Reconciliation (Check 1)

| Partition | Image Instances | Unique SHA-256 | Independent Simulated Sources | Role |
|---|---:|---:|---:|---|
| `train_1800` | `1,800` | `1,800` | `1,800` | Frozen training split |
| `temp_cal` | `1,200` | `1,200` | `1,200` | Scalar temperature fitting |
| `cp_cal` | `1,200` | `1,200` | `1,200` | Conformal quantiles & ID thresholds |
| `id_test` | `1,200` | `1,200` | `1,200` | Exchangeable ID reference |
| `benchmark_11cond` | `3,300` | `3,200` *(100 expected `no_sub` `nominal==ring_matched`)* | `300` *(100 groups × 3 classes × 11 cond)* | Untouched paired shift evaluation |
| **Non-train total** | **`6,900`** | **`6,800`** | **`3,900`** | All calibration + evaluation |
| **Grand total (incl. train)** | **`8,700`** | **`8,600`** | **`5,700`** | Entire dataset footprint |

Earlier shorthand (`n=6,900`) referred to non-training image instances without distinguishing `8,700` total instances or `3,900` non-training unique sources. **Corrected across `README.md` and `RESEARCH_REPORT.md`.**

---

## 4. Data Leakage & Source-Group Independence Audit (Checks 2 & 3)

- **Filename & SHA-256 disjointness:** `0` overlapping filenames and `0` overlapping SHA-256 digests across all 10 pairs of `{train_1800, temp_cal, cp_cal, id_test, benchmark_11cond}`.
- **Simulation RNG independence:**
  - `train_1800`, `temp_cal`, `cp_cal`, and `id_test` originate from `model1-10800-20261213/raw/` (generation seeds `{20261213, 20261214, 20261215}`), drawn via deterministic permutation `SPLIT_SEED=20261213` (`train_1800` ⊂ `perm[:2400]`; `temp_cal`/`cp_cal`/`id_test` = disjoint slices of `perm[2400:]`).
  - `benchmark_11cond` originates from `campaign="benchmark"`, `namespace=[360, 2]`: **100/100 unique `lens`, `source`, `observation`, and `redraw` streams**, **0 overlap** with `{20261213, 20261214, 20261215}`.
- **Near-duplicate sanity check (15×15 downsampled thumbnail L2²):**
  - `min L2²(benchmark_nominal, train_1800) = 406.62` vs within-benchmark nearest-neighbor `min L2² = 90.73` (median `1374.28`) and `temp_cal vs cp_cal` `min L2² = 279.00`. Smooth Einstein rings naturally share high cosine similarity (`0.999`), while pixel distances confirm **no hidden cloned sources** across partitions.
- **Label-leakage static check (Check 3):** `bench_labels` is **never** passed to `fit_temperature_scaling`, `fit_split_conformal`, or `_fit_id_selective_threshold`.
- **Minor caveat / transparency note:** `model1-10800-20261213/raw/` does not store per-image generation seeds inside `.npy` headers; independence between individual nominal images rests on the documented `gen_model1_dataset.py` run logs (`3,600` sequentially generated draws per class).

---

## 5. Cherry-Picking, Post-Hoc Choices & Unproven Claims (Check 10)

1. **`ensemble_post_ts` (`T_ens = 0.5524`) was a POST-HOC Phase 2 addition**, motivated *after* observing Phase 1 `ensemble_ts` underconfidence (`mean_conf = 0.726` vs `acc = 0.880`) and the `psf_016` `ECE` drop. It was fitted strictly on `temp_cal` (zero label leakage into `id_test` or `benchmark_11cond`), **but it must be labeled clearly as exploratory/post-hoc rather than pre-registered**.
2. **`psf_016` and `bkg_002` failure galleries** display the *highest-confidence unanimous errors* (`examples[:3]`), intentionally chosen for forensic illustration — they are **not** random draws from all images.
3. **Conformal `mondrian_lac` caveat:** `n_cal_per_class = 400` yields finite-sample quantile rank `361/400 = 0.9025` (`α=0.10`), slightly coarser than pooled `1081/1200 = 0.90083`.
4. **No causal proof of internal CNN circuits:** `ring_matched` and `bkg_002` prove sensitivity to the perturbation (paired counterfactual output shift), **not** which internal convolutional filters encode ring radius vs arc contrast.

---

## 6. Citation Audit (Check 12)

Verified directly against live `export.arxiv.org/api/query` metadata and abstracts:
- `1904.06019v3` (*Conformal Prediction Under Covariate Shift*, Tibshirani et al. 2019): **VERIFIED** (abstract matches weighted CP under covariate shift).
- `2305.15508v4` (*How to Fix a Broken Confidence Estimator*, Cattelan & Silva 2023): **VERIFIED** (matches post-hoc selective classification evaluation).
- `2611.40657v1` (*Toward a Survey-Agnostic Representation for Strong Gravitational Lensing*, Jarugula & Ćiprijanović, 2026-11-30): **VERIFIED**.
- `2612.10219v1` (*Strong Gravitational Lensing at Faint Magnitudes in Euclid DR1*, Li et al., 2026-12-07): **VERIFIED** (4,432 galaxy-scale strong-lens candidates).
- `2612.29317v1` (*A first look at galaxy-scale strong lenses with Roman*, Lines, 2026-12-17): **VERIFIED** (31 deg² Roman commissioning data).
- `2611.28983v1` (*Probabilistic Inversion of Strong Gravitational Lenses with Flow Matching Priors*, Li et al., 2026-11-21): **VERIFIED**.
- **Novelty discipline:** CAUSTIC claims **zero** novelty for temperature scaling, Split CP, deep ensembles, AURC, or cluster bootstrap. Its contribution is the controlled empirical diagnostic integration on paired lensing shifts.

---

## 7. Differentiation vs. Prior ML4SCI DeepLense Work (Check 14)

- **`ML4SCI/DeepLense-AI-Scientist` `#360` (Phases 1–3)** measured **accuracy, macro-F1, macro-AUC, per-class recall, and flip rate** using a 2-way split (`train_1800` vs `benchmark_11cond`).
- **CAUSTIC** reuses those frozen checkpoints strictly read-only to answer a **genuinely distinct scientific question** (inference-time failure detection, calibration dynamics, conformal coverage, selective abstention, and unanimous multi-seed errors) using a **5-way disjoint split** (`+3,600` unseen nominal images never used in `#360` Phase 3), uncovering **new empirical phenomena absent from `#360`**:
  1. Class-conditional conformal collapse hidden behind marginal coverage (`cdm: 1.0%` vs marginal `65.3%`).
  2. The underconfident-ensemble `ECE` illusion (defeated by `CW-ECE`/`NLL`).
  3. Per-seed `T < 1` sharpening backfire vs `T > 1` softening improvement across shifts and pooling orders.
  4. Simpson's paradox in pooled ensemble mutual information on `psf_016`.
  5. Unanimous 5-seed high-confidence error counts (`52/300` on `mass_095`, `20/300` on `bkg_002`).

---

## 8. Remaining Limitations & Recommended Next Steps (Only After User Approval)

1. Single architecture (`cnn_medium_s4`, `dropout=0.0`) and single fixed training split (`train_1800`).
2. `Model I` synthetic simulator only (truncated Gaussian PSF, zero-clipped sky noise, no LOS halos or real survey contaminants).
3. `100` paired source groups per shift condition (`±3–5 pp` binomial sampling width per class).
4. **Before publishing publicly:** Review corrected `README.md`, `RESEARCH_REPORT.md`, `CAUSTIC_AUDIT.md`, and `STUDY_GUIDE.md`; confirm the updated oral defense readiness. Do **not** expand to ResNet/ViT until you sign off on this baseline audit.
