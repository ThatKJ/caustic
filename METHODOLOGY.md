# Methodology

## 1. Scientific Question & Pre-Specified Sub-Hypotheses

CAUSTIC asks:

> *When a strong-lensing dark-matter classifier degrades under controlled physical and observational distribution shifts, can inference-time uncertainty signals calibrated strictly on independent nominal data detect failures and suppress silent high-confidence errors — or do systematic shifts produce class-asymmetric, unanimous failures that break calibration, conformal coverage, and selective abstention?*

Pre-specified before running CAUSTIC extraction/evaluation:
- **H1 (Paired instability):** Conditions with near-zero aggregate accuracy delta (`noise_redraw`, `psf_012`) still exhibit substantial source-level prediction flips; paired transition asymmetry (`(C→I − I→C) / (C→I + I→C)`) separates stochastic noise from directional boundary drift.
- **H2 (Calibration & conformal breakdown):** Methods calibrated on disjoint nominal splits achieve target coverage on exchangeable `id_test_1200`, but degrade non-uniformly under shift. Scalar temperature scaling cannot alter argmax accuracy and cannot correct class-conditional under-coverage under boundary drift. Marginal conformal coverage can hide severe worst-class under-coverage.
- **H3 (Regime-dependent selective prediction):** Uncertainty-based abstention (MSP, margin, entropy, ensemble mutual information, vote disagreement) reduces risk strongly when ranking separability survives (`psf_016`), but degrades sharply or fails on persistent unanimous errors where all 5 seeds agree on the wrong class (`ring_matched`, `mass_095`, `bkg_002` `cdm`).

## 2. Strict Leak-Free Data Partitions

All images come from the verified Shift360 `Model I` pool (zero retraining, zero modification to upstream files):

| Partition | Size | Source | Allowed Use |
|---|---:|---|---|
| `train_1800` | 1,800 (600/class) | Shift360 `train_1800` (`SPLIT_SEED=20261213`, digest `88738158...`) | Frozen training set for existing `cnn_medium_s4_seed{0..4}.pt` and `radial_baseline.npz` |
| `temp_cal` | 1,200 (400/class) | Disjoint slice from `perm[2400:]` (`partition_shuffle_seed=20261221`) | Fit scalar temperature $T$ minimizing NLL |
| `cp_cal` | 1,200 (400/class) | Disjoint slice from `perm[2400:]` | Fit Split Conformal quantiles ($\hat{q}_{1-\alpha}$, $\hat{q}_{c,1-\alpha}$) & ID selective thresholds (80% nominal coverage) |
| `id_test` | 1,200 (400/class) | Disjoint slice from `perm[2400:]` | Exchangeable in-distribution reference verification |
| `benchmark_11cond` | 3,300 (100 groups × 3 classes × 11 conditions) | Shift360 Phase 3 benchmark (`manifest_sha256`: `a36f0932...`) | Strictly untouched evaluation across paired shifts |

Pairwise SHA-256 overlap across all five partitions is programmatically verified to equal **0**. (Within `benchmark_11cond`, `no_sub` under `ring_matched` is intentionally byte-identical to `no_sub` under `nominal` — 100 expected pairs — because `no_sub` has no substructure mass to compensate.)

## 3. Models & Exact Raw-Logit Extraction

- **5-seed CNN (`cnn_medium_s4`):** VGG-like 4-stage plain convnet (`depths=[2,3,3,4]`, `widths=[32,64,128,256]`, `dropout=0.0`, 2,538,787 parameters) trained 25 epochs with AdamW (`lr=3e-4`, `wd=1e-4`, cosine schedule) on fixed `train_1800`. **Important qualification:** seeds `0..4` vary weight initialization, batch order, and augmentation RNG on one fixed training split (conditional seed variation, *not* training-data sampling variance).
- **Radial-brightness ridge baseline (`radial_baseline.npz`):** 3-px circularly averaged annular intensities (36 bins), standardized on `train_1800`, closed-form ridge regression (`alpha=10.0`).
- Raw `float64` logits are extracted directly from checkpoints (avoiding `log(p)` precision loss) and verified against existing Shift360 saved softmax probabilities (`max |Δp|`).

## 4. Mathematical Definitions (Pure NumPy)

- **Temperature scaling:** $T^* = \arg\min_{T \in [0.05, 10]} -\frac{1}{N_{\text{cal}}}\sum_{i=1}^{N_{\text{cal}}} \log \text{softmax}(z_i / T)_{y_i}$, solved deterministically via log-grid search + golden-section refinement. Because $T > 0$ is strictly monotonic on logits, $\arg\max_k (z_k / T) \equiv \arg\max_k z_k$ for every input.
- **Calibration metrics:**
  - $\text{NLL} = -\frac{1}{N}\sum_i \log p_{i,y_i}$
  - $\text{Brier} = \frac{1}{N}\sum_i \sum_k (p_{i,k} - \mathbf{1}[y_i = k])^2$
  - Equal-width $\text{ECE}_{10} = \sum_{b=1}^{10} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$, equal-mass $\text{AdaECE}_{10}$, and one-vs-rest classwise $\text{CW-ECE}_{10}$.
  - Signed confidence gap: $\frac{1}{N}\sum_i \max_k p_{i,k} - \text{acc}$ (positive = overconfident).
- **Ensemble uncertainty decomposition (`M = 5` members):**
  - Mean predictive distribution $\bar{p}(x) = \frac{1}{M}\sum_{m=1}^M p_m(x)$.
  - Total predictive entropy (normalized by $\ln K$): $H(\bar{p})$.
  - Expected entropy (aleatoric proxy): $\frac{1}{M}\sum_m H(p_m)$.
  - Mutual information / Jensen–Shannon divergence (epistemic proxy): $I = H(\bar{p}) - \frac{1}{M}\sum_m H(p_m) \ge 0$.
  - Vote disagreement: fraction of members whose argmax differs from $\arg\max \bar{p}$.
- **Split Conformal Prediction (`cp_cal`, finite-sample quantile):**
  - Quantile level $\hat{q} = s_{(\lceil (n+1)(1-\alpha) \rceil)}$ (returning $+\infty$ if $\lceil(n+1)(1-\alpha)\rceil > n$).
  - **LAC:** $s(x,y) = 1 - p_y(x)$; $C(x) = \{y : 1 - p_y(x) \le \hat{q}\}$.
  - **APS (non-randomized, deterministic):** cumulative probability of sorted classes down to $y$.
  - **Mondrian LAC:** per-class quantile $\hat{q}_c$ fitted using only calibration examples with $y = c$.
  - **Validity caveat:** Exact coverage $\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$ holds **only under exchangeability** with `cp_cal`, never unconditionally under distribution shift.
- **Selective prediction & failure detection:**
  - Sort samples ascending by uncertainty $u(x)$ with exact average-risk smoothing across tied uncertainty values.
  - $\text{AURC} = \frac{1}{N}\sum_{k=1}^N \hat{R}(k/N)$; $\text{E-AURC} = \text{AURC} - \text{AURC}_{\text{oracle}}$.
  - Failure-detection AUROC: exact Mann–Whitney U rank statistic predicting binary error $\mathbf{1}[\hat{y} \neq y]$ from $u(x)$.
  - Fixed-threshold abstention: threshold $\tau_{0.80}$ chosen strictly on `cp_cal` to retain 80% nominal coverage, then evaluated out-of-distribution on coverage, selective accuracy, and per-class rejection rates.
- **Paired reliability & statistical uncertainty:**
  - **Source-group uncertainty:** 2,000 paired percentile cluster-bootstrap replicates resampling entire source groups ($n_G = 100$, fixed seed `0`), holding trained models fixed.
  - **Optimization-seed variation:** sample SD (`ddof=1`) and two-sided 95% Student-$t$ interval (`df=4`, $t=2.776445$) across seeds `0..4`, holding `train_1800` and evaluation data fixed.
