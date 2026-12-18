# TEM image & diffraction analysis

**Microscopy Hackathon 2026 · Challenge 1.9**  
Surya Prakash Reddy Mandalreddy

[**92 predictions**](predictions.csv) · [**Illustrated walkthrough**](report/walkthrough/WALKTHROUGH.md) · [**Benchmark tables**](report/v3_comparison_tables.md) · [**Technical report**](report/V3_TECHNICAL_REPORT.md) · [**Run the analysis**](#reproduce-the-92-predictions)

Can we recover the objective lens settings from a noisy TEM image? Can we tell gold from strontium titanate when both fit the measured lattice spacing? This repository tackles both questions using the [Advanced-EM challenge kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth).

| Input | What the analysis returns | Where to inspect it |
|---|---|---|
| 60 TEM images at 200 kV, three electron doses and a noise-free condition | Defocus (nm), twofold astigmatism (nm) and axis (degrees modulo 180) | [Blind and hybrid estimators](temctf/methods.py) |
| 32 diffraction patterns at different camera lengths | Au, Si or SrTiO₃ and the cubic lattice parameter (Å) | [Diffraction classifier](temctf/diff3.py) |

**All 92 cases have predictions.** The organizers hold the challenge ground truth. The measurements below come from separate simulated benchmarks with known settings. The challenge images serve as worked examples.

## A lens setting is a testable prediction

![Candidate lens settings and residuals for ctf-000](report/walkthrough/ctf000_3_candidates_residuals.png)

For **ctf-000**, the fit estimates **−25.18 nm defocus, 11.90 nm astigmatism and a 121.7° axis**. At 50 electrons per pixel, changing only defocus by 5 nm raises the noise-weighted residual per pixel from 1.005 to 2.418. The residual image shows where the simulation stops matching the measurement.

1. **Fit the image alone.** Average windowed FFT power spectra, suppress Bragg peaks and fit the direction-dependent contrast transfer function (CTF). Represent astigmatism with two Cartesian components to handle axis wraparound.
2. **Check the specimen.** Generate a candidate exit wave with [TEM-view](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8). Compare the proposed field with alternative fields and estimate lateral displacement. An incompatible field sends the case back to the blind estimator.
3. **Refine the lens.** Propagate the complex wave through the [objective lens model](temctf/twin.py), fit the observed intensities with analytic derivatives and check the residuals. All 60 challenge images were consistent with the simulated field at (0, 0). This checks compatibility, without independently establishing the stage coordinates.

On 120 simulated wrong-field controls the hybrid rejected every incorrect field. [Inspect routing, fitted offsets and residuals for each case](local_predictions/report_hybrid_v3_v3_pooled.csv).

## When the lattice spacing fits two materials

![Detected spots and predicted reflection families for diff-001](report/walkthrough/diff001_1_spots_rings.png)

For **diff-001**, one opposite pair gives a radius of 60.65 pixels. Multiplying by 0.01142205 Å⁻¹ per pixel gives a reciprocal spacing of 0.6928 Å⁻¹. Indexing that pair as Au (220) gives **4.083 Å**. The bias-corrected fit across the indexed observations gives **4.0788 Å** before batch refinement.

The harder problem is deciding which reflections to index. In one [simulated gold case](results/v3/diff/bench/eval_v3__v3_fresh.csv) (`v3fresh_au_rand_0_T293_L800`), the best Au and SrTiO₃ lattice candidates differed by less than **0.001 Å**. V2 chose SrTiO₃. V3 correctly chose gold.

- **Separate peaks from the support.** Compare each peak with the median intensity at the same radius. Give paired spots more weight than isolated peaks.
- **Compare crystal structures.** Predict reflection families using extinction rules, approximate structure factors, multiplicity and detector coverage. Normalize their weights so that a longer list of possible reflections does not automatically win. A background component explains accidental matches.
- **Report uncertainty.** Calibrate confidence on separate specimen groups. Record weak patterns, uncertainty and the effect of [optional batch refinement](temctf/diffprior.py). The refinement can change the lattice estimate only. [See individual measurements](local_predictions/predictions_hybrid_v3_v3_unpooled.csv).

## What improved across three versions?

| Simulated benchmark | V1 | V2 | V3 |
|---|---:|---:|---:|
| CTF score / 100 · 240 new images, 8 fields | 97.25 blind | 99.97 hybrid | **99.97 hybrid** |
| Diffraction identification · 420 new patterns, 42 specimen groups | 57.6% | 60.0% | **77.1%** |
| Diffraction score / 100 · same 420 patterns | 55.05 | 56.73 | **69.44** |
| Diffraction identification · 1,500 earlier regression patterns | 85.7% | 87.7% | **96.2%** |
| Gold mislabeled SrTiO₃ · earlier benchmark | — | 185 | **24** |

On the 420-pattern benchmark, the paired diffraction score gain over V2 was **12.7 points** (95% specimen-group bootstrap interval **7.0 to 18.5**). The score combines material identification and lattice error. The 1,500 earlier patterns informed development. Treat those results as regression checks. The [report](report/V3_TECHNICAL_REPORT.md) documents the discarded gold tie-break and subsequent reliability analysis.

![Identification results by material and specimen family](figures/v3_diff_fresh_by_family.png)

**Limits worth seeing.** Weak Au identification reached only 37%. Weak SrTiO₃ identification fell from 90% to 73%. Lateral registration helped rigid shifts, while drift during exposure and blur still caused large errors. The 112 degraded CTF images scored 65.02/100. These simulations do not establish performance on experimental TEM images.

**An acquisition experiment.** With the same maximum dose budget, a single simulated exposure at 600 mm achieved 93.8% identification versus 79.2% at long camera length. A conditional second exposure reached 88.8% while using less dose on average. [Study design and limitations](report/V3_TECHNICAL_REPORT.md) · [Numerical results](results/v3/diff/camera_followup.json). Challenge predictions use only the supplied exposure.

## Reproduce the 92 predictions

Use Git, Python 3.11 and Node.js 22 or 24. Start in the repository root with an activated virtual environment. The first preparation downloads two pinned public repositories and generates specimen fields locally. No raw dataset, simulator checkout, exit wave, trained weights or runtime binary is distributed here.

```bash
git clone https://github.com/1996suryamandalreddy-maker/TEM-Image-Diffraction.git
cd TEM-Image-Diffraction
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dashboard.txt
python prepare.py
python -m pytest -q tests
python scripts/s10_challenge_predict.py --workers 4
```

The default run writes [predictions.csv](predictions.csv) and [per-case diagnostics](local_predictions/). It checks the case IDs, units and valid values before replacing the final CSV. To preserve the checked-in results, append `--out data/replay` to the prediction command.

| Goal | Command from the root |
|---|---|
| Explore a case interactively | `python -m streamlit run dashboard/app.py` |
| Rebuild comparison tables from saved benchmark rows | `python scripts/v3_50_compare.py` |
| Compare versions on the challenge without claiming accuracy | `python scripts/v3_compare_challenge.py` |
| Run without a simulator or Node | `python prepare.py --blind` then `python scripts/s10_challenge_predict.py --ctf v2_blind --out data/blind` |
| Follow the physics in Python | [Eleven tutorial notebooks](notebooks/) and [setup notes](docs/REPRODUCE.md) |

## Explore the repository

| Directory | Contents |
|---|---|
| [temctf](temctf/) | Current V3 estimators, microscope bridge, simulation, scoring and uncertainty |
| [scripts](scripts/) | Prediction entry point, validation, ablations and comparison scripts |
| [report](report/) · [figures](figures/) · [results](results/) | Technical evidence, calibration settings, derived benchmark rows and comparisons |
| [archive](archive/) | V1 and V2 research code and earlier predictions, separate from the active pipeline |
| [tests](tests/) | Lens conventions, analytic derivatives, cache integrity, diffraction, dashboard state and output checks |

[Reproduction and data provenance](docs/REPRODUCE.md) · [Version map](archive/README.md) · [Organizer scoring code](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth/score_analysis.py)

**Acknowledgments.** Challenge 1.9 was proposed by Roberto dos Reis, Northwestern University. Advanced-EM provides the simulator, challenge inputs and scoring code under their respective upstream terms. This project contributes the inverse fitting, classification, validation and interpretation workflows.
