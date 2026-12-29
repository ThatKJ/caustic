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

## Day 1 — `2026-12-21` *(Awaiting Kirtan's review before commit or Day 2)*
- **Hypothesis:** On `K=3` strong-lensing classifiers, negative raw logit margin `-(z_(1) - z_(2))` avoids softmax saturation and may outperform or differ from `MSP`, probability margin (`PM`), and normalized entropy (`H`), while pooling raw margins across differently scaled models should degrade ranking.
- **Mode:** Reading-based learning (Textbook Session 1, Chapters 1–4, PDF pp. 3–9).
- **Changes made (uncommitted, local only):**
  - Added `logit_margin_uncertainty()` + optional `logits=` parameter to `uncertainty_scores_single()` in `src/caustic/calibration.py`.
  - Added 4 unit tests in `tests/test_day1_logit_margin.py` (full suite: **`35/35 passed in 0.15s`**).
  - Added read-only benchmark script `scripts/day1_logit_margin_benchmark.py` writing `results/metrics/day1_logit_margin_benchmark.json` and `results/metrics/day1_logit_margin_table.csv`.
- **Verified empirical results:**
  - **Single-model `T`-scaling invariance:** `max |ΔAUROC| = 0.00e+00` across all 6 models × 5 conditions.
  - **Negative result — `LM` did NOT beat `MSP`, `PM`, or `H` on the CNN ensemble:** On `raw_logit_avg`, `LM` was significantly *worse* than `MSP` on **5/11** conditions after Holm–Bonferroni (`p_holm = 0.0110`), led by **`mass_1025`: `LM = 0.729` vs `MSP = 0.814` (`−0.085 [−0.105, −0.067]`) and vs `H = 0.910` (`−0.181`)** (`0/11` significant wins). Same pattern on `memTS_logit_avg` (**6/11** significantly worse, incl. `psf_016 p_holm = 0.0420`). *Why:* `z_(1) − z_(2)` ignores the 3rd class `z_(3)`, failing to distinguish a 3-way tie from a 2-way toss-up!
  - **Model-family nuance:** On the *linear* `radial_baseline`, `LM` slightly exceeded `MSP`/`H` (`nominal: 0.772 vs 0.741 vs 0.697`; `psf_016: 0.702 vs 0.674 vs 0.643`).
  - **Cross-model scale-mismatch stress test (`seed2 T=0.61 + seed3 T=1.48 + radial T=0.18`):** Raw margins differed by **8.5×** (`0.36` vs `3.06`), hurting pooled `nominal` (`raw_LM 0.707` vs `TS_LM 0.792`, `TS_MSP 0.800`) and `psf_016` (`0.674` vs `0.739`). *Surprise on `bkg_002`:* `raw_LM = 0.684` beat `TS_LM = 0.522` only because `T=0.184` amplified `radial`'s 200 wrong predictions to extreme certainty (`margin ≈ 19.1`), dominating the pooled ranking with errors!
- **Decision:** Keep `logit_margin_uncertainty` strictly as an optional baseline (do NOT replace `MSP` or `H` as primary uncertainty signals). Stop here for Kirtan's review before committing or advancing to Day 2.
