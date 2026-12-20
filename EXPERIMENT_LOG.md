# Experiment Log

## 2026-12-21 — Phase 0: Audit & Hypothesis Refinement
- Audited `research/project_radar/{RADAR_POLICY.md,opportunity_db.json,brief_2026-12-21.md}` (`LensShift-UQ` concept only, zero code).
- Audited `ML4SCI/DeepLense-AI-Scientist` (PR `#597` merged `8aa3d55`, PR `#624` open @ `3d63f93`) and `ThatKJ/deeplense-robustness-research` (`v1.0.0-checkpoints` archive).
- Verified arXiv citations directly via `export.arxiv.org/api/query` (corrected `1907.09702` → `1904.06019` for Tibshirani et al. 2019; verified `2611.40657`, `2612.10219`, `2612.29317`, `2611.28983`).
- Discovered naming collision with `Ciela-Institute/caustics` (differentiable simulator); added explicit disambiguation.
- Verified `3,600` unseen nominal images (`1,200/class` from `perm[2400:]`) have **0 SHA-256 overlap** with both `train_1800` and `benchmark_11cond`.
- Identified 100 expected duplicate SHA-256 pairs inside `benchmark_11cond` (`no_sub` under `nominal` == `ring_matched`).

## 2026-12-21 — Phase 1: Raw-Logit Extraction & First Complete Audit
- Command: `caustic extract --config configs/model1_shift_audit.yaml --out results` (MPS device, Apple Silicon).
- Result: `logits_sha256 = d9f57c82665520408ed575628940af1e0ae7d48560bdfefdb59d29632b9d0604`.
- Parity vs Shift360 saved softmax predictions: `cnn_seed0..4` max abs diff `1.20e-7` to `1.39e-7`; `radial_baseline` max abs diff `0.0`.
- Disjoint partition check: `all_disjoint = true` (`0` overlap across all 10 pairs of `{train_1800, temp_cal, cp_cal, id_test, benchmark_11cond}`).
- Temperatures (`temp_cal`, `n=1,200`): `seed0=0.8712`, `seed1=1.4144`, `seed2=0.6074`, `seed3=1.4793`, `seed4=0.8619`, `radial=0.1836`.
- Exchangeable `id_test` (`n=1,200`, `α=0.10`): `ensemble_ts` `LAC=0.9017`, `APS=0.8983`, `Mondrian=0.8958`.

## 2026-12-21 — Phase 2: Post-Ensemble Temperature Sharpening Ablation
- Discovery: `ensemble_ts` was *underconfident* on nominal (`mean_conf=0.726` vs `acc=0.880`), causing an **ECE illusion** under `psf_016` (`0.154 → 0.031` raw ECE despite `-12.0 pp` accuracy drop and `+0.17` NLL rise).
- Added `ensemble_post_ts` (`T_ens = 0.5524` fitted strictly on `temp_cal`) into `src/caustic/pipeline.py`.
- Result: slashes `id_test` ECE `0.1274 → 0.0146` (`NLL 0.4043 → 0.3309`), **yet backfires across every major shift** (`ring_matched NLL 1.663 → 2.612`; `bkg_002 NLL 1.086 → 1.667`).
- Independent verification (`caustic verify`): **`91/91` passed, `max_abs_diff = 0.0`**.

## 2026-12-21 — Phase 3–5: Figures, Tests & Observatory
- Generated 6 publication-grade PNG+SVG figures in `results/figures/` (`fig1`–`fig6`).
- Fixed 2 test expectation typos in `tests/test_paired_and_repro.py` (row 4 was also a persistent HC error; row 3 did not flip).
- Verified full pytest suite: **`28/28 passed in 0.23s`**.
- Built static dark-obsidian **CAUSTIC Observatory** (`observatory/`) exporting `16` real unanimous failure image triplets (`nominal`, `shifted`, `diff`) + `4` paired reference cutouts.
