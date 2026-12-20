# CAUSTIC Research Report
## Inference-Time Reliability, Calibration Degradation, Conformal Collapse, and Selective Prediction Under Controlled Strong-Lensing Distribution Shifts

- **Experiment ID:** `caustic_model1_reliability_v1`
- **Generated (UTC):** `2026-12-20` (IST `2026-12-21`)
- **Primary Data:** `6,900` non-training image instances (`8,700` total including `train_1800`; `8,600` unique SHA-256; `3,900` non-training independent simulated sources): `3,600` unseen nominal images (`temp_cal=1,200`, `cp_cal=1,200`, `id_test=1,200`) + `3,300` paired benchmark instances (`3,200` unique SHA-256; `100` groups × `3` classes × `11` conditions)
- **Reused Frozen Models:** 5 optimization seeds (`0..4`) of `cnn_medium_s4` (2.54M params, `dropout=0.0`, trained on `train_1800`) + `radial_baseline.npz` (36-bin annular ridge, `alpha=10.0`)
- **Verification:** `0` pairwise SHA-256/filename overlaps across all 5 partitions; parity vs Shift360 `≤ 1.39×10⁻⁷` (CNN) / `0.0` (radial); `91/91` independent metric recalculations (`max_abs_diff = 0.0`); `29/29` pytest checks passing; byte-identical fresh-venv `caustic run` reproduction (no PyTorch/`dlens`). See [CAUSTIC_AUDIT.md](CAUSTIC_AUDIT.md) for the hostile audit & bug-fix ledger.

---

## Abstract

Classifiers trained on simulated strong gravitational lenses are routinely evaluated using aggregate accuracy or ROC-AUC, yet scientific deployment depends on whether **inference-time uncertainty signals identify failures before erroneous detections enter downstream cosmology analyses**. We introduce **CAUSTIC**, a reproducible reliability audit framework combining five strictly SHA-256-disjoint data partitions, paired source-group counterfactual transitions, pure-NumPy temperature scaling, from-scratch Split Conformal Prediction (`LAC`, `APS`, class-conditional `Mondrian LAC`), selective risk–coverage benchmarking, and unanimous multi-seed error forensics. Auditing frozen `cnn_medium_s4` checkpoints (`seeds 0..4`) and a radial-brightness ridge baseline across 11 controlled physical and observational shifts yields four principal findings — including three striking negative results:

1. **Exchangeable conformal validity masks severe class-conditional collapse under shift.** On unseen exchangeable `id_test` (`n=1,200`), `LAC` (`α=0.10`) achieves `90.2%` marginal coverage (`APS: 89.8%`, `Mondrian: 89.6%`). Under shift, marginal coverage substantially overstates protection for minority-affected classes: `psf_016` retains `81.0%` marginal coverage while `axion` drops to `46.0%`; `bkg_002` retains `65.3%` marginal coverage while `cdm` collapses to **`1.0%`**; `mass_105` yields **`0.0%`** on `no_sub`; `ring_matched` yields **`0.0%`** on `axion`.
2. **The ECE Illusion.** Under `psf_016`, 5-seed ensemble accuracy drops `-12.0 pp` (`88.0% → 76.0%`) and NLL worsens (`0.420 → 0.589`), yet top-label `ECE` *appears to improve* (`0.154 → 0.031` raw; `0.143 → 0.030` member-TS) because ensemble underconfidence (`mean_conf = 0.726` on nominal) accidentally crosses downward-shifted accuracy.
3. **Nominal temperature sharpening backfires out-of-distribution.** Fitting post-ensemble temperature `T_ens = 0.5524` on `temp_cal` cuts `id_test` `ECE` by **8.7×** (`0.127 → 0.015`, `NLL: 0.404 → 0.331`), but systematically worsens NLL and overconfidence across every major shift (`psf_016`: `0.589 → 0.682`; `bkg_002`: `1.086 → 1.667`; `ring_matched`: `1.663 → 2.612`). On the radial baseline (`T = 0.1836`), `id_test` `ECE` falls `0.331 → 0.024` while `bkg_003` `NLL` explodes to **`17.89`** (`200/200` errors at `conf ≥ 0.80`).
4. **Simpson's paradox in pooled epistemic mutual information.** On `psf_016`, pooled `MI` yields `AUROC = 0.413 [0.347, 0.480]` (statistically below `0.50`; `MI − MSP = −0.317 [−0.397, −0.235]`), **not** because within-class MI is inverted (`cdm` err `0.185 vs 0.133`; `axion` err `0.087 vs 0.065`), but because `no_sub` has high inter-seed disagreement (`0.126`) with `0/100` errors while `axion` holds `64/72` errors with lower disagreement (`0.079`). Across all 11 conditions, `MI` is significantly worse than `MSP` on 7/11 and statistically indistinguishable on 4/11 (`mass_0975`: `+0.044 [−0.007, +0.098]`; `mass_1025`: `+0.042 [−0.004, +0.091]`). Under `mass_095`, `52 / 300` images become unanimous 5-seed errors at `conf ≥ 0.80`.

---

## 1. Partition Integrity & Fitted Calibration Parameters

| Partition | Size | Per Class | Role | Overlap w/ Others |
|---|---:|---:|---|---:|
| `train_1800` | 1,800 | 600 | Frozen training set (Shift360 checkpoints) | `0` |
| `temp_cal` | 1,200 | 400 | Fit scalar temperatures ($T$) minimizing NLL | `0` |
| `cp_cal` | 1,200 | 400 | Fit conformal quantiles & 80%-cov abstention thresholds | `0` |
| `id_test` | 1,200 | 400 | Exchangeable in-distribution verification | `0` |
| `benchmark_11cond` | 3,300 (3,200 unique SHA) | 100 × 11 cond | Untouched paired shift evaluation | `0` |

**Fitted temperatures on `temp_cal`:**
- `cnn_seed0`: `0.8712` · `cnn_seed1`: `1.4144` · `cnn_seed2`: `0.6074` · `cnn_seed3`: `1.4793` · `cnn_seed4`: `0.8619`
- `ensemble_post_ts` (post-ensemble sharpening): **`0.5524`**
- `radial_baseline`: **`0.1836`**

Notably, five optimization seeds of the *exact same architecture on the exact same training split* span optimal temperatures from **`0.61` (underconfident)** to **`1.48` (overconfident)** — demonstrating that calibration posture itself is highly sensitive to initialization/optimization noise.

---

## 2. Exchangeable Baseline Verification (`id_test`, `n=1,200`, `α=0.10`)

| Model | Acc | NLL | Brier | ECE | LAC@90 Cov (sz) | APS@90 Cov (sz) | Mondrian@90 Cov (worst cls) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn_seeds` mean (raw) | 0.7833 | 0.5021 | — | 0.0753 | 0.9088 | 0.9047 | 0.9088 |
| `cnn_seeds` mean (TS) | 0.7833 | 0.4780 | — | 0.0315 | 0.9085 | 0.9042 | 0.9087 |
| `ensemble_raw` | 0.8700 | 0.4163 | 0.2306 | 0.1379 | 0.9008 (1.06) | 0.8992 (1.18) | 0.9000 (0.870) |
| `ensemble_ts` (member TS) | 0.8708 | 0.4043 | 0.2229 | 0.1274 | 0.9017 (1.06) | 0.8983 (1.17) | 0.8958 (0.873) |
| `ensemble_post_ts` (`T=0.552`) | 0.8708 | **0.3309** | **0.1919** | **0.0146** | **0.9008** (1.06) | — | — |
| `radial_raw` | 0.7750 | 0.8740 | 0.5115 | 0.3312 | 0.8917 (1.39) | 0.8800 (1.56) | 0.8925 (0.880) |
| `radial_ts` (`T=0.184`) | 0.7750 | 0.5797 | 0.3252 | **0.0242** | 0.8842 (1.34) | 0.8775 (1.74) | 0.8933 (0.880) |

All split conformal methods satisfy finite-sample validity within Binomial sampling variation ($\pm \approx 1.7\%$ at `n=1,200`, `p=0.90`) on exchangeable data — validating the pure-NumPy implementation before measuring shift collapse.

---

## 3. Full 11-Condition Reliability Atlas (`ensemble_ts` unless noted)

![Reliability Atlas](results/figures/fig1_reliability_atlas.png)

| Condition | Ens Acc [95% grp CI] | AUC | Raw ECE | Post-TS ECE | Post-TS NLL | LAC@90 Marg [CI] | LAC@90 Worst Cls | MSP AUROC | MI AUROC | Unan. 5-Seed HC≥0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | 0.880 [0.847, 0.910] | 0.961 | 0.154 | 0.027 | 0.352 | 0.903 [0.873, 0.933] | 0.850 | 0.796 | 0.564 | 0 |
| `noise_redraw` | 0.860 [0.823, 0.897] | 0.953 | 0.136 | 0.040 | 0.384 | 0.893 [0.863, 0.927] | 0.810 | 0.783 | 0.553 | 0 |
| `psf_012` | 0.873 [0.840, 0.907] | 0.963 | 0.144 | 0.028 | 0.407 | 0.907 [0.877, 0.937] | 0.760 | 0.771 | 0.516 | 0 |
| `psf_016` | 0.760 [0.727, 0.797] | 0.947 | **0.031** | 0.095 | 0.682 | 0.810 [0.777, 0.843] | **0.460** | 0.730 | **0.413** | 0 |
| `bkg_002` | 0.660 [0.643, 0.677] | 0.859 | 0.159 | 0.262 | 1.667 | 0.653 [0.637, 0.667] | **0.010** | 0.658 | 0.547 | **20** |
| `bkg_003` | 0.607 [0.577, 0.637] | 0.796 | 0.156 | 0.246 | 1.700 | 0.627 [0.603, 0.650] | **0.100** | 0.739 | 0.635 | **10** |
| `mass_0975` | 0.723 [0.683, 0.763] | 0.924 | 0.050 | 0.124 | 0.851 | 0.757 [0.720, 0.797] | 0.560 | 0.757 | **0.801** | 3 |
| `mass_1025` | 0.533 [0.500, 0.567] | 0.895 | 0.197 | 0.277 | 0.957 | 0.590 [0.557, 0.623] | **0.040** | 0.836 | **0.878** | 0 |
| `mass_105` | 0.490 [0.450, 0.527] | 0.853 | 0.213 | 0.301 | 2.425 | 0.540 [0.510, 0.570] | **0.000** | 0.755 | 0.606 | 1 |
| `mass_095` | 0.387 [0.363, 0.413] | 0.852 | 0.417 | 0.485 | 2.708 | 0.380 [0.357, 0.407] | **0.030** | 0.888 | **0.890** | **52** |
| `ring_matched` | 0.347 [0.337, 0.360] | 0.640 | 0.387 | 0.527 | 2.612 | 0.367 [0.350, 0.387] | **0.000** | **0.558** | **0.543** | **15** |

---

## 4. Hypothesis Evaluation (Including Negative Results)

### H1 — Paired Instability vs. Aggregate Accuracy: **SUPPORTED**
![Paired Transitions](results/figures/fig5_paired_transitions.png)

- `noise_redraw` changes aggregate ensemble accuracy by only `-2.0 pp`, yet flips **`11.7%`** (`20 C→I`, `14 I→C`, asymmetry `+0.176`).
- `psf_012` changes accuracy by `-0.7 pp`, yet flips **`6.0%`** (`10 C→I`, `8 I→C`, asymmetry `+0.111`).
- Once directional shift sets in, asymmetry spikes cleanly: `psf_016` **`+0.600`** (`48 C→I` vs `12 I→C`), `bkg_002` **`+0.688`** (`81` vs `15`, with **`39` newly induced `conf ≥ 0.80` errors** and *positive* confidence shift `+0.066` on `C→I`!), `mass_095` **`+0.987`** (`149` vs `1`), and `ring_matched` **`+1.000`** (`160` vs `0`).

### H2 — Calibration & Conformal Breakdown Beyond Exchangeability: **SUPPORTED (with ECE Illusion discovery)**
![Conformal Collapse](results/figures/fig2_conformal_collapse.png)
![Calibration Paradox](results/figures/fig3_calibration_paradox.png)

- Nominal `LAC`, `APS`, and `Mondrian LAC` hold closely to `90%` on `id_test`, then collapse unevenly across classes under shift. Even `Mondrian LAC` (which improves `psf_016` worst-class coverage `0.460 → 0.660`) still collapses to `0.030` (`bkg_002`), `0.000` (`mass_1025`, `mass_105`), and `0.030` (`ring_matched`) because per-class calibration on nominal data cannot anticipate directional class collapse.
- Scalar temperature scaling strictly preserves argmax predictions (verified `100%` across all `5` seeds × `11` conditions in `caustic verify`). Furthermore, **nominal sharpening (`T < 1`) is dangerous under shift**: both `ensemble_post_ts` (`T=0.552`) and `radial_ts` (`T=0.184`) substantially improve ID ECE while severely degrading OOD proper scoring rules (NLL).

### H3 — Selective Prediction & Epistemic Disagreement: **PARTIALLY SUPPORTED (MI negative result)**
![Selective Prediction](results/figures/fig4_selective_prediction.png)

- **Positive result:** Simple confidence (`MSP`) and entropy still filter errors usefully whenever ranking separability persists (`psf_016` `80%` ID threshold: `76.0% → 80.6%` selective accuracy; `mass_095` `38.7% → 47.7%`; `bkg_003` `60.7% → 72.1%`). However, abstention creates severe **class-selection bias**: under `psf_016`, the fixed ID threshold rejects **`41%` of `axion`** vs only **`2%` of `no_sub`**; under `mass_095`, it rejects **`68%` of `axion`** vs **`0%` of `no_sub`**.
- **Negative result (Simpson's paradox & no significant MI wins):** Pooled epistemic `MI` is significantly *inferior* to `MSP` on 7/11 conditions (`nominal`, `noise_redraw`, `psf_012`, `psf_016`, `bkg_002`, `bkg_003`, `mass_105`) and statistically indistinguishable on 4/11 (`mass_0975`: `+0.044 [−0.007, +0.098]`; `mass_1025`: `+0.042 [−0.004, +0.091]`; `mass_095`: `+0.002 [−0.014, +0.019]`; `ring_matched`: `−0.015 [−0.045, +0.015]`). On `psf_016`, pooled `MI = 0.413 [0.347, 0.480]` reverses below `0.50` due to **cross-class base-rate confounding** (`no_sub`: high MI `0.126`, 0 errors; `axion`: low MI `0.079`, 64/100 errors) — within-class MI remains higher on errors (`cdm: 0.185 vs 0.133`, `axion: 0.087 vs 0.065`).
- **Collapse regime:** Under `ring_matched`, `MSP` (`0.558`), `MI` (`0.543`), and `vote disagreement` (`0.519`) are all barely above random guessing. Abstaining at the 80% ID threshold retains `85%` coverage and raises accuracy only from `34.7%` to `36.5%`.

---

## 5. Concrete Unanimous Failure Forensics

![Failure Gallery](results/figures/fig6_scientific_failure_gallery.png)

Actual simulated cutouts from `benchmark_11cond` reveal concrete examples where **all 5 CNN seeds simultaneously predict the same wrong class at `conf ≥ 0.80`**:
- `bkg_002`: **20** unanimous errors (**all 20 are `cdm`**, misclassified as `axion` / `no_sub` as elevated zero-clipped sky noise washes out clump contrast).
- `bkg_003`: **10** unanimous errors (**all 10 are `cdm`**).
- `mass_095`: **52** unanimous errors (**`42 cdm`, `10 axion`**).
- `ring_matched`: **15** unanimous errors (**`12 cdm`, `3 axion`**).
- `psf_016`: **0** unanimous errors at `≥ 0.80` (24 agree on the same wrong class at lower confidence — explaining why ranking survives even though `axion` recall drops sharply).

---

## 6. Scientific Conclusions & What Remains Uncertain

**What the evidence supports:**
- Aggregate accuracy, aggregate ECE, and marginal conformal coverage are each individually capable of concealing catastrophic class-conditional failure under strong-lensing distribution shift.
- Paired source-group transitions, per-class conformal coverage, proper scoring rules (`NLL`), and multi-seed agreement audits must be reported *together* to diagnose reliability honestly.
- Post-hoc nominal temperature sharpening (`T < 1`) requires explicit OOD caution.

**What remains untested (future work):**
- Cross-architecture evaluation (ResNet, $E(2)/C_4$-equivariant CNNs, ViT, SSL/MAE encoders) on the exact same 5-way disjoint protocol.
- Training-set sampling variance (additional `train_1800` draws beyond one fixed split).
- Unclipped symmetric sky noise vs. `SimpleSim` zero-clipping pedestal.
- Real survey cutouts (Euclid / HSC / Rubin) with non-Gaussian PSFs and spiral contaminants.
