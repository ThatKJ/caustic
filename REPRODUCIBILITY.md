# Reproducibility Guide

CAUSTIC separates **Analysis Reproduction** (works out of the box on any clean machine with zero PyTorch, zero GPU, and zero local datasets) from **Full Retraining & Simulation Reproduction** (external upstream tooling).

---

## Tier 1 — Independent Analysis Reproduction (No PyTorch, No Raw Datasets)

The repository bundles the compact verified raw-logit archive (`results/logits/model1_logits.npz`, `float64`), sanitized partition digests (`results/manifests/`), and exported Observatory cutout PNGs (`observatory/data/images/`).

From a clean Python `>= 3.11` environment:

```bash
git clone <your-repo-url> caustic
cd caustic
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Independently recalculate headline metrics straight from raw logits
caustic verify

# 2. Re-run the full calibration, conformal, selective-prediction & statistical audit
caustic run --config configs/model1_shift_audit.yaml \
  --logits results/logits/model1_logits.npz --out results

# 3. Regenerate all 6 publication figures (fig6 uses bundled PNG cutouts if raw .npy unavailable)
caustic figures --results results/metrics/caustic_results.json \
  --logits results/logits/model1_logits.npz --out results/figures

# 4. Run full automated unit + artifact-integrity test suite
pytest -v

# 5. Open the offline Observatory explorer
open observatory/index.html   # or: python3 -m http.server 8000 --directory observatory
```

Expected verification:
- `caustic verify`: `91/91` checks passed, `max_abs_diff = 0.0`.
- `pytest -v`: `31/31` passed.
- Re-running `caustic run` into a separate folder produces byte-identical `caustic_results.json` (excluding `generated_utc`).

---

## Tier 2 — Re-extracting Raw Logits from Frozen Checkpoints

Only required if you want to re-run PyTorch inference on the raw `.npy` cutouts:

1. Download the frozen `cnn_medium_s4` checkpoint archive (`v1.0.0-checkpoints`, SHA-256 `cc42ac2b613125c6dc1f5f7c57b737bd1e5d1c3f21faae17dbc90565ed74c6a4`) from `https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints`.
2. Arrange your read-only data directory under `$CAUSTIC_DATA_ROOT` matching `configs/model1_shift_audit.yaml`:
   - `raw_model1_pool/{no_sub,cdm,axion}/*.npy` (3,600/class)
   - `train_1800/` (canonical SHA-256 `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`)
   - `benchmark_11cond/` (`manifest_sha256` `a36f093244522606768c140f8afbae059ca3afda2a7d6573f5d2233a9b82befe`)
   - `checkpoints/` (`cnn_medium_s4_seed{0..4}.pt`, `radial_baseline.npz`)
   - `existing_eval/predictions/` (for parity check)
3. Install optional PyTorch dependency and extract:

```bash
pip install -e ".[dev,torch]"
CAUSTIC_DATA_ROOT=/path/to/your/data caustic extract --config configs/model1_shift_audit.yaml --out results
```

---

## Tier 3 — Full Simulation & Retraining Reproduction

CAUSTIC does **not** re-implement `DeepLenseSim` or retrain `cnn_medium_s4`. Full simulation and retraining require the upstream `ML4SCI/DeepLense-AI-Scientist` repository (`#360`):
- **Simulator:** pinned Python `3.10` (`deeplensesim==0.1`, `lenstronomy==1.9.2`, `numpy==1.26.4`, `astropy==5.3.4`, `pyHalo==0.1.0`).
- **Training:** `scripts/eval_model1_distribution_shift.py` with `cnn_medium_s4` (`depths=[2,3,3,4]`, `widths=[32,64,128,256]`, AdamW `lr=3e-4`, `wd=1e-4`, `epochs=25`, `batch_size=32`, cosine schedule, `dropout=0.0`, seeds `0..4`).

---

## Random Seeds & Determinism

| Component | Seed | Purpose |
|---|---:|---|
| Nominal pool split | `20261213` | Reconstructs `train_1800` vs unseen `perm[2400:]` pool |
| Calibration/ID shuffle | `20261221 + class_idx` | Splits `perm[2400:]` into `temp_cal` / `cp_cal` / `id_test` |
| Frozen model seeds | `0, 1, 2, 3, 4` | Initialization, batch order, augmentation RNG on fixed `train_1800` |
| Cluster bootstrap | `0` | `2,000` paired replicates resampling 100 source groups |
| APS nonconformity | `randomize=false` | Deterministic non-empty `u = 0` boundary convention |
