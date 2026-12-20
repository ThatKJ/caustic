# CAUSTIC Study Guide — 10-Topic Curriculum & Oral Defense

*Built so a first-year B.Tech CSE (AI & ML) student can derive, implement, audit, and defend every core algorithm and scientific conclusion in **CAUSTIC v0.1.0** without relying on an AI assistant.*

**Central story:** *Can inference-time uncertainty identify scientific ML failures under physically meaningful distribution shifts, and where does it break?*

---

## Topic 1 — Strong Gravitational Lensing & the Classification Problem
- **Intuition:** Foreground galaxy mass bends light from a background galaxy into a bright arc or **Einstein ring** of radius $\theta_E \propto \sqrt{M(<\theta_E)}$. Adding dark-matter substructure slightly perturbs both the fine arc texture *and* (if uncompensated) the total enclosed mass.
- **3 classes (`Model I`):** `no_sub` (smooth host), `cdm` (cold dark matter subhalo clumps), `axion` (wave/vortex condensate ripples).
- **Why `ring_matched` hurts so much:** It rescales `cdm`/`axion` host mass until circular mean deflection matches `no_sub`. Any classifier leaning on global ring radius/host-scale cues loses discrimination immediately (`acc: 0.880 → 0.347`).
- **Source files:** `configs/model1_shift_audit.yaml`, `observatory/data/images/ref_000_axion_*.png`, `results/figures/fig6_scientific_failure_gallery.png`.
- **Worked example:** If host mass scales by `0.95×`, $\theta_E$ shifts by $\sqrt{0.95} \approx 0.9747$ (`−2.53%` radius). On a `30 px` ring, that is `~0.76 px` radial shift — easily detected by a CNN even if it ignores fine substructure!
- **Exercise:** Load `observatory/data/images/ref_000_axion_nominal.png` and `ref_000_axion_bkg_002.png` with `PIL` + `numpy`, compute mean outer corner brightness (`r > 45 px`), and verify the positive pedestal jump.
- **Oral defense:** *Does `ring_matched` prove which internal CNN filter detects Einstein radius?* No — it proves output sensitivity to the deflection/host-scale intervention, not internal circuit localization.

---

## Topic 2 — Probability, Softmax, Entropy & Negative Log-Likelihood
- **Intuition:** A classifier outputs unconstrained real numbers (**logits** $z \in \mathbb{R}^K$). Softmax turns them into positive probabilities summing to 1. Entropy measures *spread* (uncertainty). NLL measures *surprise* at the true label.
- **Derivations:**
  - $p_k = \frac{\exp((z_k - c)/T)}{\sum_j \exp((z_j - c)/T)}$ where $c = \max_j z_j$ prevents overflow without changing $p_k$.
  - $H(p) = -\sum_k p_k \log p_k \in [0, \ln K]$ (divide by $\ln K$ to normalize to `[0, 1]`).
  - $\text{NLL} = -\frac{1}{N}\sum_i \log p_{i, y_i}$ (strictly proper scoring rule: uniquely minimized by the true conditional distribution).
- **Worked example:** `z = [2.0, 0.0, 0.0]`, `T = 1` → $e^2 \approx 7.389$, sum `= 9.389`, $p \approx [0.787, 0.107, 0.107]$. If true label is `0`, `NLL = -ln(0.787) = 0.240`. If true label is `1`, `NLL = -ln(0.107) = 2.235`.
- **Source files:** `src/caustic/metrics.py` (`softmax`, `predictive_entropy`, `nll_score`, `brier_score`).
- **Exercise:** Implement `softmax`, `entropy`, and `nll` in 12 lines of NumPy and test on `z = [1000, 1001, 999]`.
- **Oral defense:** *Why is NLL a proper scoring rule while accuracy is not?* Accuracy ignores confidence completely; predicting `0.51` and `0.99` on the wrong class incur the exact same 0/1 loss, whereas NLL explodes toward $+\infty$ as confident errors approach `p_true = 0`.

---

## Topic 3 — Calibration & Temperature Scaling
- **Intuition:** A model is calibrated when predictions saying `80%` are right `80%` of the time. Temperature scaling learns one scalar $T > 0$ on held-out `temp_cal` minimizing NLL.
- **Derivations:**
  - Equal-width $\text{ECE}_B = \sum_{b=1}^B \frac{|B_b|}{N}|\text{acc}(B_b) - \text{conf}(B_b)|$.
  - Equal-mass `AdaECE` puts `~N/B` samples per bin.
  - One-vs-rest `CW-ECE` checks calibration separately for every class $k$.
  - **Argmax invariance proof:** For $T > 0$, $z_a > z_b \iff z_a/T > z_b/T$, so $\arg\max_k \text{softmax}(z/T)_k \equiv \arg\max_k z_k$ identically.
- **Worked example (ECE Illusion):** Suppose `mean_conf = 0.726` everywhere. On `nominal` (`acc = 0.880`), `ECE = |0.880 - 0.726| = 0.154`. Under `psf_016` (`acc = 0.760`), `ECE = |0.760 - 0.726| = 0.034` — **ECE fell by 4.5× solely because accuracy dropped into the model's underconfidence!** Meanwhile `NLL` and `CW-ECE` both worsened!
- **Source files:** `src/caustic/calibration.py` (`fit_temperature_scaling`), `src/caustic/metrics.py` (`expected_calibration_error`, `classwise_ece`).
- **Exercise:** Write a 20-line golden-section search minimizing NLL over $\log T \in [\ln 0.1, \ln 10]$ and verify it recovers `T ≈ 3.0` on logits multiplied by 3.
- **Oral defense:** *Why was sharpening (`T < 1`) associated with worsened shifted NLL across all 3 `T < 1` seeds while both `T > 1` seeds improved?* Under shift, error rates rise; `T < 1` magnifies logit gaps and pushes `p_true` toward `0`, exploding `-log p_true`, whereas `T > 1` softens extreme wrong probabilities.

---

## Topic 4 — LAC, APS & Mondrian Conformal Prediction
- **Intuition:** Instead of guessing one class, output a **prediction set** $C(x) \subseteq \{0, 1, 2\}$ calibrated on `cp_cal` ($n = 1,200$) so that under **exchangeability**, $\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$ with zero distributional assumptions.
- **Derivations:**
  - Finite-sample quantile: $\hat{q} = s_{(\lceil (n+1)(1-\alpha) \rceil)}$. For `n=1,200, α=0.10`, rank is `ceil(1201 × 0.90) = 1081`.
  - **LAC:** $s(x, y) = 1 - p_y(x)$; $C(x) = \{y : 1 - p_y(x) \le \hat{q}\}$.
  - **APS (`u = 0`, Romano et al. 2020):** $E(x, y) = \sum_{\text{ranked before } y} p_{(j)}$ (`cumsum_p - sorted_p`). **Bug fix learned:** Using `cumsum_p` (`u = 1`) without a top-1 fallback emits `46.0%` empty sets on `mass_095`; `u = 0` yields `E(x, top1) = 0 ≤ qhat`, guaranteeing `0%` empty sets!
  - **Mondrian LAC:** separate $\hat{q}_c$ fitted only on `cp_cal` points with $y = c$ (`n = 400` → rank `361` at `α = 0.10`).
- **Worked example:** `p = [0.60, 0.30, 0.10]`, `qhat_LAC = 0.50` → include `y` with `p_y >= 0.50` → `C(x) = {0}`. If `qhat_APS = 0.55` → prior masses are `[0.00, 0.60, 0.90]` → only `0.00 <= 0.55` → `{0}`. If `qhat_APS = 0.65` → `{0, 1}`.
- **Source files:** `src/caustic/conformal.py`, `tests/test_conformal.py`.
- **Exercise:** Implement `lac_and_aps(p_cal, y_cal, p_test, alpha=0.10)` from scratch and assert `empty_rate == 0.0` for APS when `p_test = [[0.999, 0.0005, 0.0005]]`.
- **Oral defense:** *Why does Split Conformal NOT guarantee 90% coverage on `bkg_002`?* Exchangeability between `cp_cal` and `bkg_002` is broken! Even Mondrian CP fails under directional shift (`bkg_002` `cdm = 3.0%`).

---

## Topic 5 — Ensemble Uncertainty & Mutual Information
- **Intuition:** Average $M = 5$ models' probability vectors to get $\bar{p}(x)$. Total uncertainty splits into **within-model uncertainty** (aleatoric proxy) plus **between-model disagreement** (epistemic proxy / mutual information).
- **Derivation:**
  $$I(Y; \Theta \mid x) = H(\bar{p}) - \frac{1}{M}\sum_{m=1}^M H(p_m) \ge 0$$
  Non-negativity holds by **Jensen's inequality** because Shannon entropy $H$ is strictly concave.
- **Worked example:** Two models predict `[0.9, 0.1]` and `[0.1, 0.9]`. Mean $\bar{p} = [0.5, 0.5]$, $H(\bar{p}) = \ln 2 \approx 0.693$. Each member has $H(p_m) = -(0.9\ln 0.9 + 0.1\ln 0.1) \approx 0.325$. Therefore $I = 0.693 - 0.325 = 0.368$ (high epistemic disagreement!). If both predict `[0.5, 0.5]`, $I = 0.693 - 0.693 = 0.000$ (pure aleatoric ambiguity!).
- **Source files:** `src/caustic/calibration.py` (`ensemble_uncertainty_decomposition`).
- **Exercise:** Verify in Python that `I == 0` when all 5 seeds output identical vectors, and compute `I` for `[0.98, 0.01, 0.01]`, `[0.01, 0.98, 0.01]`, `[0.01, 0.01, 0.98]`.
- **Oral defense:** *Why are 5 same-architecture, same-split seeds a weaker ensemble than heterogeneous architectures?* They share inductive biases and training data, so they frequently err unanimously (`52/300` on `mass_095`, `20/300` on `bkg_002`).

---

## Topic 6 — AUROC, Ranking Statistics & Simpson's Paradox
- **Intuition:** Failure-detection AUROC asks: *"If I pick one wrong prediction and one right prediction uniformly at random, what is the probability the wrong one has higher uncertainty?"* (`0.50` = random coin flip.)
- **Exact Mann–Whitney U Decomposition:**
  Every `(error, correct)` pair either shares the same true class ($y_e = y_c$) or crosses classes ($y_e \neq y_c$):
  $$\text{AUROC}_{\text{pooled}} = w_{\text{within}} \cdot \text{AUROC}_{\text{within}} + w_{\text{cross}} \cdot \text{AUROC}_{\text{cross}}$$
- **Worked Simpson's Paradox Example:**
  - Class 0 (`no_sub`): 4 correct with MI `0.80..0.90`, 0 errors.
  - Class 1 (`axion`): 1 correct with MI `0.10`, 3 errors with MI `0.20..0.30`.
  - **Within-class AUROC = `1.00`** (perfect!), **cross-class AUROC = `0.00`**, and `w_within = 3/15 = 0.20` → **`AUROC_pooled = 0.20 × 1.0 + 0.80 × 0.0 = 0.20`!**
  - Exact same structure drives CAUSTIC's `psf_016` pooled `MI AUROC = 0.413 [0.347, 0.480]`.
- **Source files:** `src/caustic/metrics.py` (`binary_auroc`, `decompose_auroc_within_vs_cross`), `tests/test_metrics.py`.
- **Exercise:** Print `pooled`, `within`, `cross`, `w_within`, and `reconstruction_error` from `results/metrics/caustic_results.json` for `psf_016` and confirm exact identity.
- **Oral defense:** *Does `MI − MSP = +0.042 [−0.004, +0.091]` on `mass_1025` prove MI and MSP are equal?* **No!** Non-significance (CI spans 0) means the data are inconclusive at `n = 100` groups — it is *not* formal equivalence.

---

## Topic 7 — Bootstrap Confidence Intervals, Wilson Intervals & Experimental Independence
- **Intuition:** Separate **source-sampling uncertainty** (cluster bootstrap resampling entire 3-class source groups, $n_G = 100$), **binomial proportion uncertainty** (exact Wilson score CI for class coverages `n=100` or `n=400`), **optimization-seed variation** (Student-$t$, `df=4`, $t_{0.975}=2.7764$), and **multiple-testing risk** (Holm–Bonferroni adjustment across $m = 10$ or $11$ conditions).
- **Derivation (Wilson 95% CI):** Avoids naive Wald collapse at $k=0$ or $k=n$ (`[0, 0]` is absurd for `0/100`!). At `0/100`, Wilson gives **`[0.000, 0.037]`**.
- **Worked example (Holm–Bonferroni):** Raw p-values `[0.01, 0.02, 0.04, 0.20]` (`m=4`). Sorted × `(m - rank)`: `0.04, 0.06, 0.08, 0.20` (enforce running max!).
- **Source files:** `src/caustic/stats.py`, `src/caustic/provenance.py`.
- **Exercise:** Compare Wald vs. Wilson 95% CIs at `k/n = 1/100`, `0/100`, and `50/100`.
- **Oral defense:** *Why must you resample source groups instead of individual images?* Each group couples `no_sub`, `cdm`, and `axion` with shared latent lens/source/observation streams; image-level resampling underestimates variance.

---

## Topic 8 — Distribution Shift & Robustness
- **Taxonomy in CAUSTIC:**
  - *Stochastic control:* `noise_redraw` (independent Poisson/sky draw).
  - *Observational shifts:* `psf_012`, `psf_016` (pre-noise Gaussian blur); `bkg_002`, `bkg_003` (zero-clipped elevated sky noise).
  - *Physical shifts:* `mass_095`, `mass_0975`, `mass_1025`, `mass_105` (host-mass perturbation); `ring_matched` (circular deflection matched to `no_sub`).
- **Paired transition accounting:** Every image in `nominal` maps 1-to-1 to the same source in each shift → `C→C`, `C→I`, `I→C`, `I→I`, `asymmetry = (C→I − I→C) / (C→I + I→C)`.
- **Key insight:** `noise_redraw` has tiny accuracy delta (`−2.0 pp`) yet `11.7%` flips (`asym +0.18`); `ring_matched` has `63.7%` flips (`asym +1.00`, `160 C→I` vs `0 I→C`).
- **Source files:** `src/caustic/metrics.py` (`paired_transition_profile`), `results/figures/fig5_paired_transitions.png`.
- **Exercise:** Verify in Python that `C→C + C→I + I→C + I→I == 300` and `(I→C - C→I)/300 == acc_shifted - acc_nominal` on every condition.
- **Oral defense:** *Why doesn't Tibshirani et al. (2019) importance-weighted conformal prediction solve `ring_matched` or `bkg_002` automatically?* It requires covariate shift ($P(Y|X)$ unchanged); altering deflection compensation or sky clipping alters the effective observation map and induces boundary drift.

---

## Topic 9 — Complete CAUSTIC Execution Pipeline
- **Tier 1 (zero PyTorch / zero raw datasets):** `caustic verify` → `caustic run` → `caustic figures` → `pytest -v` → `open observatory/index.html`.
- **Tier 2 (checkpoint re-extraction):** `CAUSTIC_DATA_ROOT=/path caustic extract`.
- **Tier 3 (upstream retraining/simulation):** external `ML4SCI/DeepLense-AI-Scientist` + pinned Python `3.10` `DeepLenseSim`.
- **Exact data accounting:** `1,800` train + `1,200` `temp_cal` + `1,200` `cp_cal` + `1,200` `id_test` + `3,300` `benchmark_11cond` (`3,200` unique SHA-256) = **`8,700` total instances (`8,600` unique SHA-256; `6,900` non-train instances; `3,900` non-train independent sources; `5,700` total independent sources)**.
- **Source files:** `src/caustic/cli.py`, `src/caustic/pipeline.py`, `results/manifests/EXPERIMENT_MANIFEST.json`.
- **Exercise:** Create a brand-new temp venv with `python3 -m venv`, install `pip install -e ".[dev]"`, and verify `caustic run` reproduces `caustic_results.json` byte-for-byte.
- **Oral defense:** *Why did you separate `temp_cal` from `cp_cal`?* Fitting temperature on `cp_cal` would optimistically bias `cp_cal` nonconformity scores and break exact exchangeability with `id_test`.

---

## Topic 10 — Scientific Limitations & Alternative Experiments
- **What CAUSTIC does NOT prove:** Real-telescope performance (Euclid/LSST/HST/Roman), cross-architecture rankings, training-split sampling variance, or internal CNN circuit causality.
- **Alternative experiments to defend:**
  1. Cross-architecture comparison ($C_4$-equivariant CNN, ResNet, ViT) on the exact same 5-way disjoint protocol.
  2. Multi-split `train_1800` replication (Bouthillier et al. 2021) to separate data-sampling variance from optimization-seed variance.
  3. Unclipped symmetric Gaussian sky noise vs. `SimpleSim` zero-clipping pedestal (`expected.clip(min=0)`).
  4. Supervised/unsupervised prior-shift or logit-bias recalibration vs. zero-shot nominal calibration.
- **Source files:** `LIMITATIONS.md`, `CAUSTIC_AUDIT.md`, `RELATED_WORK.md`.
- **Oral defense:** *What is the single strongest reason a sceptical referee could still question generalizing these findings?* One architecture (`cnn_medium_s4`, `dropout=0.0`), one fixed training split (`train_1800`), and one synthetic simulator (`Model I` with truncated Gaussian PSF and zero-clipped uncorrelated noise).

---

## Rapid-Fire 5-Minute Oral Checklist
1. Reconcile `8,700` / `8,600` / `6,900` / `5,700` / `3,900` from memory.
2. Prove $\arg\max_k \text{softmax}(z/T)_k = \arg\max_k z_k$ for $T > 0$.
3. Explain the `APS` `u = 0` vs `u = 1` empty-set bug fix.
4. Derive `AUROC_pooled = w_w * AUROC_w + w_c * AUROC_c` and explain `psf_016` Simpson's paradox.
5. Distinguish *statistical non-significance* (`MI − MSP` CI spanning 0 on `mass_1025`) from *equivalence*.
6. Separate *pre-specified* tests from *post-hoc exploratory* analyses (`ensemble_post_ts`, decomposition, multi-bin ECE, Holm–Bonferroni).
