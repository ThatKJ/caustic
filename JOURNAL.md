# CAUSTIC Daily Research Journal

*Honest, timestamped engineering and research log documenting hypotheses, experiments, bugs, negative results, failures, decisions, and Kirtan's own understanding checks.*

---

## 2026-12-21 — Pre-Day 1 (Preliminary Prototype & Audit Baseline)

- **Status:** Preliminary research prototype created locally and subjected to a hostile 14-check independent audit (`CAUSTIC_AUDIT.md`). No Git commits or remote pushes have been made yet.
- **Key discoveries during prototype & audit:**
  1. **Bug caught & fixed (`conformal.py`):** Initial deterministic `APS` used `cumsum_p <= qhat`, emitting `46.0%` empty sets on `mass_095` and `22.0%` on `bkg_002`. Fixed to standard Romano et al. (2020) non-empty `u = 0` convention (`cumsum_p - sorted_p`).
  2. **Simpson's paradox in pooled `MI` AUROC (`psf_016` & `mass_095`):** Exact Mann–Whitney decomposition verified `reconstruction_error ≤ 1.1e-16`:
     - `psf_016`: pooled **`0.413 = 0.185 × 0.633 [0.534, 0.726] + 0.815 × 0.363 [0.297, 0.429]`** (reversal! `within > 0.50`, `pooled < 0.50`).
     - `mass_095`: pooled **`0.890 = 0.069 × 0.318 [0.167, 0.480] + 0.931 × 0.932 [0.906, 0.958]`** (opposite direction!).
  3. **Multiplicity check (Holm–Bonferroni, `m=11`):**
     - `MI − MSP` on `psf_016` (`−0.317 [−0.397, −0.235]`) survives (`p_holm = 0.0110`), as do 7/11 negative gaps.
     - `MI ≠ 0.50` on `psf_016` does **NOT** survive family-wise adjustment (`p_raw = 0.0120 → p_holm = 0.0720`).
     - `MI − MSP` on `mass_0975`/`mass_1025` spans zero (inconclusive — **not** equivalence).
  4. **Temperature sharpening pattern:** All 3 `T < 1` seeds (`0, 2, 4`) worsened shifted NLL; both `T > 1` seeds (`1, 3`) improved shifted NLL; replicated across 4 ensemble pooling orders. Scoped strictly as an empirical observation on this `Model I` benchmark.
- **Decision (Pivot):** Pause one-shot `v0.1.0` release prep. Treat this directory as a preliminary prototype and execute **7 real daily milestones** (`ROADMAP_7DAY.md`) with math-first teaching, independent coding exercises, honest single commits per day's work, and explicit stop gates.
- **Next step:** Awaiting Kirtan's approval on (a) baseline repository hygiene / truthful initial commit, and (b) starting Day 1.

---

## Day 1 — *(Pending approval)*
- **Hypothesis / Goal:**
- **Math foundations reviewed:**
- **Independent exercise completed by Kirtan:**
- **Changes made & tests verified:**
- **Failures / surprises / negative results:**
- **Decision / open question for Day 2:**
