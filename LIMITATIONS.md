# Limitations & Scope Boundaries

1. **Simulated data only — not real astronomical survey data.**
   All results derive from the `DeepLenseSim` Model I strong-lensing simulation recipe (`150×150` single-channel cutouts, circular Gaussian PSF truncated at $3\sigma$, uncorrelated zero-clipped Gaussian background + Poisson noise, no line-of-sight halos, no spiral galaxy contaminants, no real detector artifacts). Conclusions apply strictly to this controlled benchmark and must **not** be extrapolated as performance claims for Euclid, Rubin/LSST, HST, or Roman pipelines.

2. **One training split & one CNN architecture (`dropout=0.0`).**
   The 5 CNN checkpoints share a single 1,800-image training split (`train_1800`), a single architecture (`cnn_medium_s4`, 2.54M parameters), and `dropout=0.0`. Measured seed dispersion captures optimization/initialization/augmentation variance *conditional on `train_1800`*, **not** training-set sampling variance (Bouthillier et al., 2021) and **not** cross-architecture generalization (ResNet, equivariant CNNs, ViT, SSL/MAE remain future work).

3. **Ensemble members are same-architecture, same-split seeds.**
   Our 5-seed ensemble varies initialization, mini-batch order, and augmentation RNG — weaker diversity than heterogeneous-architecture or multi-split ensembles. Consequently, unanimous 5-seed errors may be even more common here than in diverse ensembles, though shared inductive-bias shortcuts (e.g., `ring_matched`) often affect multiple architectures alike.

4. **Finite sample size in shifted evaluation (`100` source groups / `300` images per condition).**
   Each condition contains 100 paired source groups × 3 classes = 300 images. While cluster bootstrapping captures group-level sampling variability, class-conditional metrics (100 images per class) have noticeable sampling noise (~±3–5 pp for binomial proportions near 0.5). In contrast, `temp_cal`, `cp_cal`, and `id_test` each contain 1,200 unseen nominal images (400/class).

5. **Conformal prediction assumptions.**
   Finite-sample split conformal guarantees ($\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$) require exchangeability between `cp_cal` and evaluation points. Under physical and observational shifts, exchangeability is violated; CAUSTIC measures the empirical magnitude of breakdown rather than claiming distribution-free validity under shift.

6. **Temperature scaling cannot alter classification accuracy or fix boundary drift.**
   Scalar temperature scaling multiplies all logits by $1/T$ ($T > 0$), leaving argmax predictions identically unchanged. It can only recalibrate global confidence sharpness (`NLL`, `Brier`, `ECE`), not repair class-asymmetric recall collapses (`psf_016` `axion → cdm`, `bkg_002` `cdm → axion`).

7. **No post-hoc target-label adaptation or importance weighting applied.**
   CAUSTIC intentionally evaluates *zero-shot inference-time* reliability using only nominal calibration data (`temp_cal`, `cp_cal`). It does not test oracle target-domain recalibration or covariate-shift likelihood-ratio reweighting (which would require $Y|X$ invariance that is not guaranteed under `ring_matched` or `bkg_*` clipping shifts).

8. **Zero-clipped noise pedestal in `Model I`.**
   In `DeepLens.simple_sim()`, `expected.clip(min=0)` clips negative background draws before Poisson sampling, raising the outer sky floor under `bkg_002`/`bkg_003`. Real sky-subtracted imaging exhibits symmetric zero-mean background fluctuations. This amplifies the radial ridge baseline's collapse via standardized outer-bin slopes.

9. **Non-randomized deterministic APS.**
   Our primary APS evaluation uses deterministic cumulative sums (`randomize=False`), which is conservative (slightly larger sets and slightly higher coverage on ID data) and fully reproducible without randomization noise.

10. **Software verification ≠ scientific truth.**
    Passing unit tests, SHA-256 checks, and independent metric recalculation verifies computational correctness and leak-free evaluation — it does **not** prove any physical interpretation or generalize beyond the tested experimental scope.
