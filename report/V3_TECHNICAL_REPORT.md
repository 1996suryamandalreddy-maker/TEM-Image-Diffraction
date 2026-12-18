# TEM image and diffraction analysis | Technical report

This research record describes the original V3 experiments. For the portable GitHub edition, follow the [release instructions](../README.md). Local runtime logs and intermediate caches are excluded.

Every number below is produced by a script in `scripts/` and stored in `results/v3/`; scores use the official
`score_analysis.py` imported unmodified.

**How to read the numbers (plain language).**
* *Independent* = scored against known simulation settings on specimens that were never used to design, select or
  calibrate the method. The **fresh** sets (new specimens, new seeds, built for V3 and see the selection and reliability caveats below) are the main evidence.
* *Regression* = V2's old test set. V2's errors on it shaped V3's design, so it shows "no step backwards", not
  independent accuracy.
* *Agreement* = two methods give the same answer on a challenge case. There is no challenge truth here; agreement is
  never accuracy.
* *95 % CI* = cluster bootstrap over independent specimens (all images of one specimen are resampled together).
  With few specimens the interval is wide; the number of specimens ("groups") is always given.

---

## 1. Summary

| | V1 | V2 | **V3** |
|---|---|---|---|
| CTF, fresh fields (240 images, 8 specimens) | blind 97.25 | blind 99.04, hybrid 99.97 | **hybrid 99.97** (no change) |
| CTF, old test set (240 images, 12 fields, regression) | blind 98.24 | blind 99.10, hybrid 99.99 | **hybrid 99.99** |
| CTF, degraded images (fresh, 112) | – | 64.84 | **65.02** (shifts fixed; drift/blur not) |
| Diffraction, fresh (420 patterns, 42 specimens): accuracy / score | 0.576 / 55.0 | 0.600 / 56.7 | **0.771 / 69.4** |
| Diffraction, V2 test set (1500, regression) | 0.857 / 84.6 | 0.877 / 85.9 | **0.962 / 90.8** |
| Gold called SrTiO₃ (V2 test set) | – | 185 | **24** |
| Confidence calibration error (ECE), fresh diffraction | – | 0.143 | **0.038** |

All rows are identical across versions (`report/v3_comparison_tables.md`, `scripts/v3_50_compare.py`; V1 run by
V3 code from the untouched V1 folder on the fresh sets, archived V1 runs rescored on the old sets). Paired V3 − V1 on
fresh diffraction +14.4 (CI +8.3 … +20.4); on fresh CTF +2.7 (+1.8 … +3.7).
Paired V3 − V2 on fresh diffraction: **+12.7 points** (95 % CI +7.0 … +18.5, 42 specimens, 420 rows);
accuracy +17 percentage points (+9 … +25).

What changed, in TEM terms:
1. **Diffraction identification** no longer asks "which material's rings pass through most spots" (which favours
   SrTiO₃ whenever gold's rings are seen, because SrTiO₃ has every gold ring when a ≈ 4.0 Å). It asks how likely the
   observed spots are for each material, *including the rings that should be there but are not*, and only counts
   spots that stand clearly above the carbon speckle at their own radius.
2. **No hidden default.** V2 (and the first V3 attempt) answered "gold" whenever a pattern had no usable spot at all.
   V3 decides such patterns from the radial ring profile and labels them "quality: none".
3. **Probabilities mean what they say** (calibrated on separate calibration specimens).
4. **Reproducible, self-contained** installation with keyed caches, tested launchers and isolated outputs.
5. **CTF:** the V2 hybrid was already near the scoring ceiling on clean images; V3 adds registration for laterally
   shifted fields. The blur/drift model was tested and rejected (documented).

---

## 2. Baseline and fair comparison
* `scripts/v3_00_baseline.py` → `results/v3/baseline/manifest.json` (hashes of code, data, calibrations and
  predictions; environment; seeds) and `rescore.json`. **Rescored, not regenerated**: V2's archived benchmark CSVs
  were re-scored with the official function and reproduced exactly: CTF test 240 images, V2 blind 99.101, hybrid
  99.986; diffraction 1315/1500, 85.896; all 185 errors Au → SrTiO₃; the 220 weak cases all gold; 1100/1100 correct at
  p ≥ 0.90; 95 % lattice-interval coverage 0.861 (1312 intervals, 3 missing).
* **Documentation contradictions resolved:** V2's README said "20 held-out gold fields"; the test set has **12**
  fields (4 `nb_test` + 8 `xyzg_test`). V2 said all degraded images "fell back to blind"; its own record shows
  **170 blind / 10 twin** routes.
* **Splits.** Calibration (bias, κ, temperature, quality edges) → validation (method choice) → frozen → fresh test
  (the discarded tie-break and reliability revisions below limit strict independence). Fresh specimens have their own seeds (`provenance.seed_for`), all images of one parent specimen stay
  together, and split membership is asserted at build time. The frozen choices are hashed into each evaluation file
  (`frozen_choice_sha256`).
* **Isolated outputs:** all V3 runs write to `results/v3/`; V2's archived results in `results/` are read only.

## 3. Reproducibility
| issue | fix | test / evidence |
|---|---|---|
| s04 shared RNG: lattice draw and Au coordinates coupled (3.9921 Å label vs 4.0027 Å replay) | archive preserved; V3 structures use per-specimen, per-operation seeds; labels checked against the atoms (nearest-neighbour estimate within 2e-3 Å), inconsistent pairs rejected, never relabelled | `tests/test_reproducibility.py::test_v2_s04_rng_coupling_reproduced`, `..._labels_match_structure`; V3 build: 0 rejections |
| simulator cache keyed on job id only | key = physics inputs + XYZ content hash + engine version; mismatch refused; truncated dumps regenerated; atomic writes (Python and Node) | empty / full / partial / reordered / interrupted / changed-setting / changed-XYZ / mismatched-header tests |
| benchmark resume could mix configurations | resume only under identical method, options, CTF code, calibrations and rows | `temctf/bench.py::cache_key`, `diffbench3.run` |
| rebuild determinism | full rebuild of the V3 diffraction set in an isolated folder | 196/196 dumps, 98/98 structures and rows **bit-identical** (`results/v3/diff/rebuild_check.json`) |
| prediction path depended on V1 folder | Pinned Git checkouts via `prepare.py` and local Node.js | `test_prediction_path_does_not_use_v1`; resource check `scripts/v3_check_resources.py` |
| launchers | `setup_windows.ps1`: project-local `.venv`, pinned tested versions, Python ≥ 3.10 and resource checks, optional groups; `run_all.ps1`: exit code checked after every step, log, configurable workers, no stale success message; `run_dashboard.ps1`: dependency check | clean environment built from scratch (5.8 min); in it all 69 tests pass, all 11 notebooks execute and `run_all.ps1` finishes (exit 0, 43 s, same prediction hash); `run_all.ps1 -SelfTestFailure` stops with exit 1 |
| s10 | one recommended command; always fresh; pooling in memory (idempotent); unpooled file always written; schema, ids (60 + 32), classes, units, finite values, blanks, angle ∈ [0, 180) validated before atomic writes; only the default run updates `predictions.csv` | `tests/test_predict_validation.py` (9 corruptions rejected); two clean runs into empty folders + the default run: predictions byte-identical (sha256 e8b78c69…), reports differ only in the timing column |

## 4. Diffraction

### 4.1 What went wrong in V2 (confusion reproduced)
All 185 errors were gold called SrTiO₃. Causes, measured:
1. **Ring subset.** Primitive cubic allows every N = h²+k²+l²; fcc allows N = 3, 4, 8, 11, … So at a_STO ≈ a_Au
   (3.99–4.02 Å) every gold ring is also an SrTiO₃ ring and "explained spot weight" can never prefer gold.
2. **Speckle counted as spots.** At high dose and noise-free, the carbon speckle passes a Poisson significance test;
   the 120-spot cap was saturated by speckle. Probe on simulated patterns: above 6× ring contrast 72 % of on-ring spots
   but only 1.1 % of off-ring maxima survive (4×: 77 % vs 11.6 %).
3. **No gold in the selected area** (contrast ratio ≈ 1): no method can identify these.
4. **The documented 110 veto never fired:** `MUST_THR = 0.0` makes `wr / w_sp < 0` impossible.
5. **Hidden default:** with no spots, all scores tie and the first name ('au') wins.

### 4.2 V3 method (details: `docs/diffraction.md`, code `temctf/diff3.py`)
Speckle-relative spot contrast → ring-mixture likelihood per material (structure factor × multiplicity^γ × detector
visibility; plus a "no crystal" model) → evidence integrated over a (±3 %) → calibrated probabilities → V2's
least-squares lattice fit (unchanged estimator) with calibrated bias/κ → deployable quality from observed pixels.

### 4.3 Selection (validation data only)
Objective: mean of the official scores on the V3 validation parents (280 patterns, 28 parents) and the V2-archive
calibration fields (1380). V2 on the same rows: 56.7 / 83.0 (mean 69.9).

| variant (round 3, after removing the default) | V3 val | V2-archive cal | mean |
|---|---|---|---|
| **c0 = 4 (frozen)** | 69.7 (0.789) | 86.4 (0.930) | **78.07** |
| c0 = 6 | 69.6 | 86.5 | 78.06 |
| c0 = 8 | 69.1 | 86.2 | 77.68 |
| c0 = 10 | 69.0 | 86.1 | 77.55 |
| lower fallback threshold 2 | 67.8 | 86.3 | 77.08 |
| no lower-threshold retry | 67.5 | 84.4 | 75.96 |
| *no profile fallback (= gold default; measured, not eligible)* | *70.5* | *86.8* | *78.64* |

Rejected in round 1 (with the default still present, so only relative conclusions): zone-axis consistency check
(SrTiO₃ bicrystals → Si), γ = 0 or 1, ±4 % lattice span, Poisson spot weights (51.1 on V3 val), Si 200/222 weight
5 % or 30 %. **Superseded run:** the first frozen choice (c0 = 8) and its fresh scores (0.85 / 75.2) were inflated by
the gold default and must not be quoted (discarded intermediate results excluded).

### 4.4 The 110 rule (`results/v3/diff/veto_study.json`)
| variant | V3 val acc / score | true-class false rejections | V2-archive cal acc / score |
|---|---|---|---|
| V2 as shipped (never fires) | 0.586 / 56.7 | 0 | 0.865 / 83.03 |
| hard rule, any spot weight | 0.675 / 61.6 | 28 | 0.868 / 83.06 |
| hard rule, 5 % of weight | 0.700 / 63.0 | 37 | 0.869 / 83.07 |
| hard rule, 15 % | 0.650 / 59.0 | 62 | 0.847 / 81.1 (133 false rejections) |
| **V3 soft, visibility-aware** | **0.789 / 69.7** | – | 0.930 / 86.4 |

A hard rule helps V2 but falsely rejects the true material in 28–62 of 280 validation patterns (mostly SrTiO₃ whose
110 ring is weak or off the detector). The soft likelihood keeps the information without the false rejections. V2's
code is left as shipped (it is the baseline); its comments are documented as wrong.

### 4.5 Calibration (calibration split only; `results/v3/diff/calibration.json`)
1660 patterns, 47 specimen groups. Temperature T = 0.374 (log loss 0.23). Lattice bias: Au +0.0026, Si +0.0015,
SrTiO₃ +0.0006 Å; σ inflation κ: Au 2.72, Si 1.41, SrTiO₃ 2.25. Quality: `none` if the best crystal explains the
spots no better than random positions (evidence ratio < 0); `good` from 8.57 (≥ 99 % calibration accuracy).
Patterns with no indexable pair get the empirical σ of such cases (Au 0.058 Å), so every row now has an interval.

### 4.6 Results (frozen; `results/v3/diff/evaluation.json`)
**Fresh (independent; 42 parents, 420 patterns):**

| | V2 | V3 |
|---|---|---|
| accuracy (95 % CI) | 0.600 (0.48–0.72) | **0.771 (0.70–0.84)** |
| official score (95 % CI) | 56.7 (45.4–67.9) | **69.4 (60.7–77.5)** |
| confusion: Au → STO / Au → Si | 101 / 3 | 19 / 33 |
| Si → STO / Si → Au | 54 / 4 | 21 / 7 |
| STO → Si / STO → Au | 5 / 1 | 14 / 2 |
| Brier / ECE | 0.398 / 0.143 | **0.279 / 0.038** |
| p ≥ 0.90: correct / n | 126 / 126 | 237 / 245 (8 Si errors) |
| no spot evidence (rows / accuracy) | 15 / 0.80 (gold default) | 41 / 0.46 (flagged) |
| lattice: 95 % interval coverage (rows with interval / all rows) | 0.847 (16 missing) / 0.476 | 0.877 (0 missing) / 0.676 |
| lattice MAE on rows both identify correctly (234) | 0.0084 Å | **0.0070 Å** |
| s / pattern | 1.47 | 0.41 |

By family (accuracy V2 → V3): Au [110] 0.82 → **0.97**, Au random 0.33 → **0.80**, Au weak 0.12 → **0.37**,
Si weak 0.50 → **0.78**, Si zone 0.53 → **0.75**, STO weak 0.90 → *0.73*, STO zone 1.00 → 1.00.
By camera length: V3 better at every L (600 mm 0.67 → 0.91; 2000 mm 0.49 → 0.61).
By deployable quality (V3): good 0.96 (127), weak 0.87 (171), none 0.44 (122).
Reliability (`figures/v3_diff_reliability.png`): on fresh data stated confidence follows observed accuracy (ECE
0.037). On the regression set V3 is *under*-confident below p ≈ 0.8 (e.g. stated 0.41, observed 0.63): those are
all 98 patterns below p = 0.45 are gold (24 decided from the radial profile, the rest from weak spots), and on that set gold is the commonest answer among weak patterns. The calibration does not know this, which is correct: it must not learn "weak ⇒ gold".

**Regression (V2 test set, 1500 patterns, 25 field groups):** V2 0.877 / 85.9 → V3 **0.962 / 90.8**; gold → SrTiO₃
185 → 24; p ≥ 0.90: 1301/1303 correct; ECE 0.029; retrospective strong subset (selected with truth, diagnostic only)
V2 0.972 / 95.6, V3 0.977 / 95.4. Paired score +4.9 (CI −1.5 … +12.7: 25 groups only, so not significant on its own).
V2's "1100/1100 at p ≥ 0.9" claim is verified (true, on this set); on fresh data V2's confident calls were also all
correct (126/126) but covered only 30 % of the patterns.

**Regressions to be aware of:** SrTiO₃ weak patterns (0.90 → 0.73 fresh) and Si → STO/Au errors at long camera length.
Lattice MAE over *all* correctly identified rows rises (fresh 0.011 → 0.020 Å) because V3 now identifies many weak
patterns whose lattice is poorly determined; on identical rows it is better (above).

### 4.7 Batch pooling (`results/v3/diff/pool_validation_{selection,fresh}.json`)
200 simulated batches per scenario. Mean change in batch score (fresh / selection), and share of batches made worse:

| scenario | always pool | adaptive (default) |
|---|---|---|
| all room temperature | +4.4 / +6.0, never worse | +4.4 / +6.0, never worse |
| heated | −0.2 / +0.3 (53 % worse) | 0.0 |
| strained (off-curve) | −0.2 / −0.5 (58 %) | 0.0 |
| mixed | −0.5 / +0.3 (64 %) | 0.0 |
| small (5 patterns) | −0.5 / +0.2 | +0.0 |
| outlier-heavy | +0.5 / +1.0 | 0.0 |
| wrong material | −0.2 / +0.1 | 0.0 |
| 75 % room temperature | +1.8 / +2.7 | +0.6 / +0.7 |

Adaptive = pool only when the batch's own EM room-temperature weight ≥ 0.7 (no truth). Pooling changes only the
lattice column (asserted in s10); raw, bias-corrected and pooled values and a `prior_dominated` flag are reported.
V2's claim that a physical-range clip is "always applied" was false (never called) and has been corrected.

### 4.8 Camera-length follow-up experiment (`results/v3/diff/camera_followup.json`)
Question: when a pattern taken at a long camera length (1500 or 2000 mm) is not confident, does a second exposure of
the same area at 600 mm help? 215 fields (95 specimen groups; V3 validation + fresh, V2 test), doses D = 20, 50,
200 counts/px, equal total dose budget 2D. Assumes no beam damage or drift between exposures. This is an experiment
only; it changes no default and the challenge cases are single images.

| strategy | accuracy | score | mean dose used |
|---|---|---|---|
| one pattern at the long L (dose 2D) | 0.792 | 67.5 | 2D |
| first at long L (dose D); if p < 0.9 a second at 600 mm, evidence combined | 0.888 | 80.0 | 1.43D |
| one pattern at 600 mm (dose 2D) | **0.938** | **87.5** | 2D |

Paired (95 % CI, 95 groups): follow-up − fixed +12.6 (+8.8 … +16.8); short − fixed +20.0 (+14.7 … +25.8);
short − follow-up +7.4 (+4.4 … +10.5). The follow-up triggered in 43 % of cases and lowered the score in 453 of 1290
(the 600 mm pattern measures the lattice less precisely). **Practical advice:** for identification and lattice
measurement of these specimens, record at a short camera length (~600 mm) in the first place; if a long camera
length was used and the result is not confident, a short-camera-length re-exposure recovers about two thirds of the
difference.

## 5. CTF and digital twin
* **Conventions verified by tests** (`tests/test_ctf_conventions.py`, 12 tests): units (nm ↔ Å), defocus sign
  (underfocus negative; overfocus +40 nm recovered), astigmatism axis and wrap at 10/95/170°, near-zero A, Poisson
  variance = mean, dose = mean counts, twin recovery noise-free, MTF identity, registration, blur search.
* **Selection on degraded validation images** (every 2nd of 112; 2 V2 val fields per kind):

| degradation | V2 blind | V2 hybrid | V3 reg (**frozen**) | V3 blur | V3 both |
|---|---|---|---|---|---|
| shift 3 / 15 / 40 px | 98.9 / 99.2 / 99.4 | same | **100.0 / 100.0 / 99.5** | as V2 | as reg |
| blur 1.0 / 1.5 / 2.5 px | 68.2 / 21.5 / 0.0 | same | same | same | same |
| drift 1 / 3 / 6 px | 98.1 / 0.0 / 0.0 | same | same | same | same |
| readout 5, contamination 0.5, rotate 2°, scale 2 % | 98.7, 97.9, 95.4, 73.9 | same | same | same | same |
| flat noise only | 0 (no twin accepted) | same | same | same | same |
| mean (56) | 60.80 | 60.80 | **60.94** | 60.80 | 60.94 |
| clean V2 val (60) | – | 99.988 | 99.988 | 99.988 | 99.988 |
| s / image | 30 | 245 | **108** | 248 | 116 |

The blur/drift model measures the drift length correctly (3.0 and 6.0 px on the drift rows) but the refit still
leaves χ²/px 1.1–1.9, so the residual check rejects it (correctly: accepting would mean trusting a model that does not
explain the image). Negative result; kept optional (`HybridV3(blur=True)`).

* **Fresh clean fields (240 images, 8 specimens):** V2 blind 99.035 (95 % CI 98.83–99.23); V2 hybrid 99.974; **V3
  hybrid 99.974** (99.93–99.996); all 240 routed to the twin; paired V3 − V2 hybrid 0.0000. By dose (V3): 50 → 99.91,
  200 → 99.99, 1000 → 100.0, noise-free → 100.0. Tails: lowest V3 score 95.8 (astigmatism < 1.5 nm, where the axis
  is ill-defined; that regime averages 99.42 over 8 images); lowest V2 blind score 76.5.
* **Regression (old test set, 12 fields, 240 images), rerun with V3 code:** V2 blind 99.101 and V2 hybrid 99.986
  reproduce the archived V2 numbers exactly (largest per-image difference 0.0); V3 hybrid 99.986 (99.973–99.995).
* **Wrong-field control** (every 2nd fresh image, 120, the twin is handed another specimen field): V2 and V3 both
  route all 120 to the blind fit (0 false twin acceptances), score 99.16. Noise-only control (flat noise, no
  specimen): no twin accepted, every image flagged unreliable by the V3 flag.
* **Optional ML accelerator re-checked on the fresh fields** (the CNN never saw them): CNN-guided blind 98.63 vs plain
  blind 99.04, paired −0.41 (95 % CI −1.18 … 0.00), not faster (10.1 vs 9.7 s under the same load). It stays off by
  default and is not needed by any result (confirms V2's negative result).
* **Fresh degraded images** (112 = 14 degradations × 8 images, 8 fresh fields; `results/v3/ctf/evaluation.json`,
  `figures/v3_ctf_imperf_fresh.png`):

| degradation | V2 blind | V2 hybrid | **V3 hybrid** | V3 route |
|---|---|---|---|---|
| lateral shift 3 / 15 / 40 px | 98.5 / 99.4 / 99.5 | same as blind | **100.0 / 100.0 / 99.8** | twin (40 px: 5 twin, 3 blind) |
| drift 1 / 3 / 6 px | 97.5 / 8.9 / 0.0 | same | same | blind |
| blur 1.0 / 1.5 / 2.5 px | 87.5 / 46.2 / 0.0 | same | same | blind |
| readout noise, contamination, rotation 2°, scale 2 % | 98.1, 98.8, 95.5, 78.0 | same | same | blind |
| flat noise, no specimen | 0 | 0 | 0 | blind (flagged) |
| **mean (112)** | 64.84 | 64.84 | **65.02** | 21 twin / 91 blind |
| s / image (parallel load, different background load; see text) | 10 | 224 | 84 | |

  Paired V3 − V2 hybrid: +0.17 (95 % CI +0.09 … +0.27, 8 fields). The gain is only on shifted fields. Drift ≥ 3 px and
  blur ≥ 1.5 px remain unsolved by every version: the Thon rings are smeared in a way none of the image models
  explain (V3's blur/drift model finds the drift length but still fails the residual check). On shifted fields V3 is
  much faster (12–45 s vs 73–229 s per image) because a registered field no longer triggers the global search (0 vs
  4–8 retries of 8). The other run times are not comparable: the V2 hybrid ran while other jobs loaded the CPU.
  Pixel-scale errors (2 %) cannot be detected from one image (defocus ∝ pixel²); calibrate magnification.

* **Reliability flag — corrected after a fresh-set finding.** The first V3 flag (blind route reliable when the
  ring-order margin ≥ 0.02) called 8 failed images "reliable" (score < 50; 7 of them drift 3–6 px). Both warning
  signs are in the blind fit itself: a competing Thon-ring order that fits almost as well (margin), and a broad
  defocus uncertainty (σ_Δf). A new rule, margin ≥ 0.05 **and** σ_Δf ≤ 0.28 nm, was chosen on development data only
  (992 blind fits from V2's stress sets and the V3 validation degraded set; at most 3 % of good fits may be flagged;
  `scripts/v3_31_ctf_reliability.py`, `temctf/post/reliability.py`, `results/v3/ctf/reliability_*.json`):

| set | flag | flagged reliable | reliable but score < 50 | failures caught | good fits flagged | mean score of reliable |
|---|---|---|---|---|---|---|
| development (992) | old | 922 | 34 | – | 4 | 94.5 |
| development (992) | **new** | 882 | **12** | – | 15 (1.8 %) | 96.3 |
| fresh degraded (112) | old | 83 | 8 | 28 / 36 | 0 | 86.5 |
| fresh degraded (112) | **new** | 71 | **1** | **35 / 36** | 0 | **94.6** |
| fresh clean (240), blind only | old = new | 239 | 0 | – | 1 | 99.0 |

  Because the problem was noticed on the fresh set, the fresh numbers for this one flag are "after a look", not fully
  blind; no estimate changed. The flag is applied in the prediction report, the command-line pipeline (confidence
  class "low") and the dashboard.
* **Stage (0, 0).** The challenge field ch_0_0 is the TEM-view stage origin; per challenge case the hybrid records
  compatibility z, registration offset, χ² and route (s10 report). Compatibility shows that the field explains the
  image, not that the stage was exactly at (0, 0); the blind route works without any field.

## 6. Dashboard and explanation
* Results are stored with a key of the inputs (case/upload hash, part, calibration, method, field). Changing any of
  them removes old numbers (`dashboard/state.py`); Streamlit AppTest regression test switches case, field and method
  and checks that stale results disappear (`tests/test_dashboard_state.py`). Uploads go to a temporary folder (no
  longer into `data/`); missing optional readers give a message instead of a crash.
* Walkthrough for ctf-000 and diff-001 with diagnostics diff-009/015/016/025/030 and a labelled Au → SrTiO₃ error:
  `report/walkthrough/WALKTHROUGH.md` (notebook 11 shows the same).

## 7. Challenge cases (agreement only) and proof runs
* **Challenge predictions** (`predictions.csv`, run `local_predictions/run_hybrid_v3_v3_pooled.json`): all 60 CTF
  images routed to the twin (compatible field, χ² ≈ 1); the diffraction batch was estimated room-temperature
  (weight 0.96 ≥ 0.7), so adaptive pooling was applied. V3 vs V2 vs V1: same specimen for 32/32 patterns; CTF
  agreement score 100 for every case; largest pooled lattice difference 0.0005 Å (unpooled V3 vs V2 pooled 0.020 Å,
  diff-016). V3's per-case report flags the weak patterns (diff-000/005/009/013/015/016/021/023/025/030) and the
  low-confidence diff-030 (p = 0.69). There is no truth for these cases, so agreement says nothing about accuracy.
* **Stage (0, 0) audit** (`local_predictions/report_hybrid_v3_v3_pooled.csv`): for every CTF case the report records
  the blind result, compatibility z (48–100; incompatible would be < 8), the fitted lateral offset (largest
  0.0035 Å, i.e. none), the residual check (χ²/px 0.99–1.02 on the 45 noisy images; relative residual < 10⁻³ on the
  15 noise-free ones) and the route. All 60 pass, and all are flagged `reliable`. The challenge images are therefore
  consistent with the TEM-view field at stage (0, 0) with no lateral offset. This is a consistency check of the
  specimen model, not proof of the stage readout.

## 8. Issue → change checklist
| review item | files | test / evidence | before → after | status | limitation |
|---|---|---|---|---|---|
| baseline manifest, rescoring | scripts/v3_00_baseline.py | results/v3/baseline | reproduced exactly | verified | – |
| 20 vs 12 fields; 170/10 routing | README, REPORT | baseline rescore | corrected | verified | – |
| s04 RNG coupling | xyzgen, v3_10 | test_reproducibility | coupled → per-specimen seeds | verified | archive keeps old labels (flagged) |
| keyed caches, atomic writes | simulate, dump.mjs, provenance, bench, diffbench3 | 8 cache tests, rebuild check | unkeyed → keyed, bit-identical rebuild | verified | – |
| V1-independent prediction path | config, external/ | path test, clean env | V1 needed → self-contained | verified | – |
| launchers | setup/run_all/run_dashboard.ps1, requirements-*.txt | clean setup, failure self-test | silent failures → exit codes | verified | Windows only |
| s10 | s10_challenge_predict.py | test_predict_validation, 3 runs | – | verified (identical hashes) | – |
| Au → STO errors | diff3.py | evaluation.json | 185 → 24 (regression) | verified | weak/no-gold patterns stay undetermined |
| hidden gold default | diff3.py (V2 unchanged) | test_diff_no_default | default → flagged profile decision | verified | profile fallback ≈ 46 % accurate |
| MUST_THR / 110 veto | docs/diffraction.md, veto study | veto_study.json | never fired → soft rule | verified | V2 code kept as is |
| confidence calibration | v3_12, stats.py | reliability, Brier, ECE | ECE 0.143 → 0.038 (fresh) | verified | 8 confident Si errors on fresh |
| lattice coverage | v3_12 (κ, sigma_fallback) | evaluation.json | 0.847 (16 missing) → 0.877 (0 missing) | verified | below 95 % nominal |
| pooling | diffprior.py docs, v3_14, s10 | pool_validation_*.json | always → adaptive | verified | assumes exchangeable batch |
| clipping claim | diffprior.py | – | corrected | verified | – |
| camera-length follow-up | v3_15 | camera_followup.json | 67.5 → 80.0 (follow-up); 87.5 if short L from the start | verified | simulation only; no beam damage assumed |
| CTF conventions | test_ctf_conventions | 12 tests | – | verified | – |
| shift / drift / blur | twin.py, methods.HybridV3 | imperf_val/fresh | shifts → twin (+0.17, CI 0.09–0.27); blur/drift unsolved | partly | drift ≥ 3 px, blur ≥ 1.5 px still fail |
| reliability flag | post/reliability.py, v3_31 | test_reliability, reliability_*.json | confident failures 8 → 1 (fresh degraded) | verified | chosen after a fresh-set look |
| dashboard state | dashboard/app.py, state.py | test_dashboard_state | stale results shown → cleared | verified | – |
| walkthrough | v3_40_walkthrough.py | figures checked | – | verified | challenge cases: no truth |
