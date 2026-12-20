# Related Work & Comparable Projects Audit

*Every paper and repository below was verified directly via `export.arxiv.org/api/query`, GitHub inspection, or local repository audit on December 19–21, 2026. CAUSTIC does not claim novelty for established statistical techniques (temperature scaling, split conformal prediction, deep ensembles, risk–coverage curves, or paired cluster bootstrap); its contribution is the controlled experimental integration and empirical diagnostic evaluation on paired strong-lensing distribution shifts.*

> **Naming disambiguation:** **CAUSTIC** (singular; *"Understanding where scientific machine learning breaks"*) is an independent reliability, calibration, and shift-audit framework for scientific ML classifiers. It is **not** affiliated with **`Ciela-Institute/caustics`** (plural), the differentiable PyTorch strong-lensing simulator.

---

## 1. Strong Gravitational Lensing & Dark Matter Substructure

| Reference | Central Research Question | Method & Evaluation | Key Strengths | Limitations / Gap Relative to CAUSTIC |
|---|---|---|---|---|
| **Alexander et al. (2020)**, *ApJ* 893, 15 (`arXiv:1909.07346`) | Can CNNs distinguish smooth halos, CDM subhalos, and vortex DM in simulated strong lenses? | 3-class CNN classification on `lenstronomy` mock images (AUC/ROC on clean splits) | Established the Model I 3-class benchmark used by ML4SCI DeepLense | No evaluation of calibration degradation, conformal coverage, or paired observational shifts |
| **Diaz Rivero & Dvorkin (2020)**, *Phys. Rev. D* 101, 023515 (`arXiv:1910.00015`) | Can CNNs directly detect DM substructure while controlling mass compensation? | CNN sensitivity probes with negative convergence-sheet compensation | Explicitly flagged Einstein-radius / PSF / noise confounding | Does not evaluate selective abstention, conformal sets, or ensemble disagreement |
| **Alexander et al. (2023)**, *ApJ* 954, 28 (`arXiv:2112.12121`, `doi:10.3847/1538-4357/acdfc7`) *(6 authors incl. Hanna Parul)* | Can UDA + equivariance bridge simple-to-realistic lensing simulation domains? | Unsupervised domain adaptation & $E(2)$-equivariant CNNs; total mass matched across classes | Strong mock-to-mock domain-adaptation gain | Assumes unlabeled target-domain data; does not test zero-shot calibration or abstention |
| **Filipp, Hezaveh, & Perreault-Levasseur (2025)**, *ApJ* 989, 226 (`arXiv:2411.05905v2`) | How robust are neural ratio / posterior estimators to one-parameter-at-a-time shifts? | Systematic single-parameter nuisance shifts on simulation-based inference posteriors | Shows in-distribution accuracy does not guarantee OOD posterior calibration | Focuses on population-level SBI posterior coverage rather than discrete 3-class classifiers or selective prediction |
| **Ćiprijanović et al. (2022)**, *MLST* 3, 035007 (`arXiv:2112.14299v3`) | How do galaxy classifiers degrade across LSST survey noise depths (Y1 vs. Y10)? | Observational noise/PSF shifts inside same simulator family + latent drift diagnostics | Closest astrophysics analogue for same-simulator observational shifts | Galaxy morphology (not DM substructure); no conformal or paired-transition reliability atlas |
| **Jarugula & Ćiprijanović (2026)** (`arXiv:2611.40657v1`) | Can representations generalize across heterogeneous lensing surveys? | Survey-agnostic strong-lensing representation learning | Addresses cross-survey deployment directly | Representation focus rather than post-hoc failure detection & conformal reliability |
| **Li et al. (2026)** (`arXiv:2612.10219v1`) | How to find faint strong lenses in Euclid DR1 at scale? | Multi-stage ML search on real Euclid DR1 imaging | Demonstrates real-survey faint-regime stakes | Lens finding (binary discovery), not 3-class DM substructure reliability under shift |
| **Lines (2026)** (`arXiv:2612.29317v1`) | What do galaxy-scale strong lenses look like in early Roman imaging? | Observational Roman lens characterization | Anchors upcoming survey-shift motivations | Observational study, not classifier uncertainty benchmarking |
| **Li et al. (2026)** (`arXiv:2611.28983v1`) | How to invert strong lenses probabilistically? | Flow-matching priors for strong-lens inversion | Modern generative posterior modeling | Inverse modeling, not classifier abstention/calibration under paired shifts |

---

## 2. Calibration, Conformal Prediction & Selective Classification

| Reference | Core Contribution | Mathematical Basis | What CAUSTIC Uses / Questions |
|---|---|---|---|
| **Guo et al. (2017)** (`arXiv:1706.04599v2`) | Modern neural networks are overconfident; scalar temperature scaling fixes ECE/NLL | $\hat{p} = \text{softmax}(z / T)$, $T > 0$ fitted by NLL minimization | Used strictly as a calibration baseline; CAUSTIC explicitly verifies scalar $T$ **cannot** change argmax accuracy |
| **Kull et al. (2019)** (`arXiv:1910.12656v1`) | Classwise ECE & Dirichlet calibration beyond top-label confidence | One-vs-rest calibration error averaged across classes | CAUSTIC reports `cw_ece` alongside top-label `ece` and equal-mass `ada_ece` |
| **Lakshminarayanan et al. (2017)** (`arXiv:1612.01474v3`) | Deep ensembles yield strong predictive uncertainty under shift | Averaging $M$ independently initialized networks; entropy/mutual information | CAUSTIC evaluates 5 initialization/optimization seeds on fixed `train_1800` (and explicitly distinguishes this from multi-split ensembles) |
| **Ovadia et al. (2019)** (`arXiv:1906.02530v2`) | Benchmarks uncertainty methods under dataset shift (corruption severities) | NLL, Brier, ECE across ImageNet-C / CIFAR-10-C | Direct methodological template for shift-severity reliability curves |
| **Hendrycks & Gimpel (2017)** (`arXiv:1610.02136v3`) | Maximum Softmax Probability (MSP) baseline for error/OOD detection | $u_{\text{MSP}}(x) = 1 - \max_k p_k(x)$ | Primary baseline in all selective-prediction comparisons |
| **Hendrycks & Dietterich (2019)** (`arXiv:1903.12261v1`) | Common corruptions benchmark (ImageNet-C) | Controlled synthetic perturbations across severities | Inspires structured perturbation taxonomy while CAUSTIC adds physics-paired source groups |
| **Geifman & El-Yaniv (2017, 2019)** (`arXiv:1705.08500v2`, `arXiv:1901.09192v4`) | Selective classification, risk–coverage curves, AURC | Sort by uncertainty, measure cumulative risk vs. coverage | Core selective-prediction evaluation metric (with exact tie-averaging and E-AURC) |
| **Sadinle, Lei, & Wasserman (2019)** (`arXiv:1609.00451v2`) | Least Ambiguous Set-Valued Classifier (LAC) | Nonconformity $s(x,y) = 1 - p_y(x)$ | Implemented from scratch in `caustic.conformal` |
| **Romano, Sesia, & Candès (2020)** (`arXiv:2006.02544v1`) | Adaptive Prediction Sets (APS) | Cumulative sorted probability score | Implemented from scratch in `caustic.conformal` |
| **Angelopoulos & Bates (2021)** (`arXiv:2107.07511v6`) | Finite-sample conformal tutorial & RAPS | $\hat{q} = \lceil(n+1)(1-\alpha)\rceil / n$ quantile | Exact finite-sample quantile rule used in CAUSTIC |
| **Ding et al. (2023)** (`arXiv:2306.09335v2`) | Class-conditional (Mondrian) conformal prediction | Separate quantile $\hat{q}_c$ per class $c$ | Tests whether class-conditional calibration resists asymmetric shift collapse |
| **Tibshirani et al. (2019)** (`arXiv:1904.06019v3`) | Conformal prediction under covariate shift | Density-ratio weighted quantile ($Y\|X$ invariant) | Explains why *naive* weighting is invalid when shifts change the observation map / induce boundary drift |
| **Barber et al. (2023)** (`arXiv:2202.13415v5`) | Conformal prediction beyond exchangeability | Coverage-gap bound via total variation of non-exchangeability | Theoretical framing for why CAUSTIC never promises unconditional shift coverage |
| **Podkopaev & Ramdas (2021)** (`arXiv:2103.03323v4`) | Distribution-free UQ under label shift | Importance-weighted CP for $P(Y)$ shift | Contrasted with physical/observational shift in lensing |
| **Cattelan & Silva (2023/2024)** (`arXiv:2305.15508v4`) | Post-hoc calibration effects on selective classification | Evaluates whether calibration improves risk–coverage | Motivates comparing raw vs. temperature-scaled selective rankings explicitly |

---

## 3. Comparable Open-Source Software & ML4SCI Ecosystem

| Repository | Purpose | Strengths | Limitations / Difference vs. CAUSTIC |
|---|---|---|---|
| **`ML4SCI/DeepLense-AI-Scientist`** | Multi-agent lensing experiment workflows & `#360` shift benchmark | Reproducible Model I shift generator (`benchmark_11cond`), strict zero-overlap test gating, multi-seed intervals | Focuses on accuracy, macro-F1, macro-AUC, and flip rate; does **not** include independent calibration split, temperature scaling, conformal prediction sets, or selective-prediction diagnostics |
| **`ThatKJ/deeplense-robustness-research`** | Public Phase 3 `#360` report & `v1.0.0-checkpoints` archive | Verified SHA-256 checkpoint distribution & clean Phase 3 accuracy/confusion report | Accuracy/flip report only; CAUSTIC reuses the frozen checkpoints strictly read-only to test a distinct UQ/reliability hypothesis |
| **`zysymu/DeepLense-Domain-Adaptation`** | PyTorch UDA pipeline for DeepLense GSoC | Implements unsupervised domain adaptation across lensing domains | Focuses on improving target-domain accuracy via adaptation, not inference-time reliability auditing or abstention |
| **`Ciela-Institute/caustics`** | Differentiable PyTorch strong-lensing simulator | GPU-accelerated, differentiable ray-tracing | Simulator only (unrelated software; noted for naming clarity) |
| **`MAPIE`** (`scikit-learn-contrib/MAPIE`) | General-purpose conformal prediction library | Broad CP variants, risk control, sklearn-compatible | Heavy general wrapper; CAUSTIC implements transparent ~150-line NumPy Split CP (LAC/APS/Mondrian) so every line can be verified and taught from first principles |
| **`torch-uncertainty`** | PyTorch/Lightning UQ training framework | Ready-to-train ensembles, Bayesian layers, MIMO | Training-centric framework; CAUSTIC audits frozen checkpoints across paired physics counterfactuals |
| **`netcal` / `uncertainty-toolbox`** | Calibration & diagnostic metric packages | Standardized ECE/reliability plots | General-purpose, no paired clean→shifted transition accounting, no group-aware cluster bootstrap, no unanimous multi-seed error forensics |

---

## 4. LensShift-UQ (`PROJECT RADAR`) vs. CAUSTIC

| Dimension | Original `LensShift-UQ` Proposal | Final `CAUSTIC` Project |
|---|---|---|
| **Implementation state** | Concept entry in `research/project_radar/` (0 code) | Implemented, tested, independently verified Python package + Observatory UI |
| **Models & data** | Assumed DeepLense ResNet-18 logits (not locally present) | Actual verified frozen `cnn_medium_s4` (5 seeds, 2.54M params) + `radial_baseline.npz` + **3,600 verified disjoint nominal images** + **3,300 paired 11-condition images** |
| **Experimental design** | Generic corruptions (noise, blur, masks, 16:1 imbalance) | **Paired simulated source-group counterfactuals** (`100` matched groups × `3` classes × `11` conditions) separating physical (`mass_*`, `ring_matched`) vs. observational (`noise_redraw`, `bkg_*`, `psf_*`) shifts |
| **Core scientific question** | Does AUC drop and conformal coverage collapse under shift? | **Can inference-time uncertainty calibrated on disjoint nominal data detect failures and prevent silent confident errors — and when do class-asymmetric boundary drifts vs. unanimous collapse defeat abstention?** |
| **Calibration hygiene** | Single calibration/test concept | **Strict 4-way SHA-256-disjoint nominal split:** `train_1800` / `temp_cal_1200` / `cp_cal_1200` / `id_test_1200` + untouched `benchmark_11cond` (3,300 images) |
| **Conformal claim discipline** | Proposed importance-weighted CP fix unconditionally | Explains explicitly why covariate-shift reweighting requires $Y\|X$ invariance, reports exact exchangeable `id_test` validity first, then exposes **both marginal and class-conditional** collapse under shift |
| **Novel diagnostic emphasis** | Aggregate ECE, Brier, PR-AUC, coverage gap | Adds **paired transition asymmetry** (`C→I` vs. `I→C`, persistent vs. induced HC errors), **unanimous 5-seed confident error forensics**, **ensemble epistemic decomposition** (MI vs. aleatoric entropy vs. vote disagreement), and **per-class selective rejection bias** |
