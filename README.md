# TEM image and diffraction analysis

**Microscopy Hackathon 2026  /  Challenge 1.9**<br>
Surya Prakash Reddy Mandalreddy

[**Two-page summary**](presentation/Project_Summary.pdf)  ·  [**Six-slide presentation**](presentation/TEM_Analysis.pptx)  ·  [**92 predictions**](predictions.csv)  ·  [**Run the code**](#reproduce-the-92-predictions)

**Which lens settings produced this image? Which crystal produced this pattern?** The Python pipeline estimates defocus, twofold astigmatism and its axis from 60 TEM images. It identifies gold, silicon or strontium titanate and estimates the lattice parameter from 32 diffraction patterns.

The [challenge organizers](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth) hold the 92 reference answers. The scores below come from separate simulations with known settings.

**[Two workflows and results](#how-accurate-are-the-two-methods)** · [Illustrated walkthrough](report/walkthrough/WALKTHROUGH.md) · [Timed video script](presentation/Video_Script.pdf)

## What happens when the operator changes focus?

![Predicted CTF squared for the best fit, 5 nm defocus shift and 45 degree axis rotation. Full-image Poisson deviance rises from 1.005 to 2.418 and 6.769.](figures/lens/settings.png)

**Read the rings from left to right.** The bright bands show spatial frequencies the lens transfers strongly. Changing defocus changes the spacing. Rotating the astigmatism axis rotates the pattern. These are model calculations of CTF² on identical frequency axes (±0.39 Å⁻¹). Each number underneath measures the fit of the corresponding **full simulated image** to the counts in `ctf-000`.

| Fit for ctf-000 | Estimate |
|---|---:|
| Defocus | −25.18 nm |
| Twofold astigmatism | 11.90 nm |
| Axis | 121.7° |

At 50 electrons per pixel, shifting only defocus by 5 nm **more than doubled the fitting error**. To check how sharply the data constrain the answer, I evaluated a 61 × 61 grid around the fitted focus and axis, holding astigmatism magnitude fixed.

<p align="center"><img src="figures/lens/minimum.png" width="570" alt="Local map of the fit around the estimated lens settings. The lightest point is the lowest deviance."></p>

[Recreate the 3,721-point study](scripts/lens_study.py) after preparation with `python scripts/lens_study.py`. The origin represents the fitted settings. The map checks sensitivity around that fit. The organizers retain the true settings.

### When should the digital twin be trusted?

1. **Fit the image alone.** Average windowed FFT power spectra, suppress Bragg peaks and fit the direction-dependent contrast transfer function (CTF). Represent astigmatism with two Cartesian components to handle axis wraparound.
2. **Check the specimen.** Generate a candidate exit wave with [TEM-view](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8). Compare the proposed field with alternative fields and estimate lateral displacement. An incompatible field sends the case back to the blind estimator.
3. **Refine the lens.** Propagate the complex wave through the [objective lens model](temctf/twin.py), fit the observed intensities with analytic derivatives and check the residuals. All 60 challenge images were consistent with the simulated field at (0, 0). This checks compatibility, without independently establishing the stage coordinates.

On 120 simulated wrong-field controls the hybrid rejected every incorrect field. [Inspect routing, fitted offsets and residuals for each case](local_predictions/report_hybrid_v3_v3_pooled.csv).

## Which crystal fits the diffraction pattern?

| Simulated gold on carbon at 800 mm | Two crystal candidates |
|:---:|:---|
| <img src="figures/gold.png" width="265" alt="Diffraction pattern of simulated gold on carbon"> | **Known lattice parameter** 3.9821 Å<br><br>**Trial estimates** Au 3.9883 Å and SrTiO₃ 3.9890 Å<br><br>The [classifier](temctf/diff3.py) uses the predicted reflection strengths and the measured spot distribution to identify **gold**. The refined estimate is **3.9827 Å**. |

- **Separate peaks from the support.** Compare each peak with the median intensity at the same radius. Give paired spots more weight than isolated peaks.
- **Compare crystal structures.** Predict reflection families using extinction rules, approximate structure factors, multiplicity and detector coverage. Normalize their weights so that a longer list of possible reflections does not automatically win. A background component explains accidental matches.
- **Report uncertainty.** Calibrate confidence on separate specimen groups. Record weak patterns, uncertainty and the effect of [optional batch refinement](temctf/diffprior.py). The refinement can change the lattice estimate only. [See individual measurements](local_predictions/predictions_hybrid_v3_v3_unpooled.csv).

[See how a pair of (220) reflections gives a lattice estimate for diff-001](report/walkthrough/WALKTHROUGH.md).

## How accurate are the two methods?

| TEM images | Diffraction patterns |
|---|---|
| Fit the contrast transfer function to the averaged Fourier spectrum. | Find the beam center and pair opposite spots. |
| Check the candidate specimen and refine compatible cases with the digital twin. | Compare peaks with the carbon background and test allowed reflections. |
| Report defocus, astigmatism and axis angle. | Report material, lattice parameter and confidence. |

| Simulated benchmark | Result |
|---|---:|
| Lens fitting score on 240 images from 8 specimen fields | **99.97 / 100** |
| Mean absolute errors in defocus, astigmatism and axis | 0.0055 nm, 0.0090 nm, 0.078° |
| Correct material identification on 420 patterns from 42 groups | **324 / 420 (77.1%)** |
| Combined material and lattice score | 69.44 / 100 |
| Mean absolute lattice error for correctly identified crystals | 0.020 Å |

Drift and blur reduced lens accuracy. Weak diffraction spots made crystals harder to identify. Performance on experimental TEM data remains untested.

## What would I change at the microscope?

| 2,000 mm camera length | 600 mm camera length |
|:---:|:---:|
| <img src="figures/L2000.png" width="345" alt="Long camera length shows a small number of reflections"> | <img src="figures/L600.png" width="345" alt="Shorter camera length brings more reflections onto the same detector"> |

**Same simulated SrTiO₃ field, same detector.** The shorter camera length brings more reflections into view. These noise-free illustrations use a logarithmic intensity scale. The performance figures below come from a separate dose-controlled experiment across 95 specimen groups.

| Acquisition strategy | Correct identification |
|---|---:|
| One exposure at 1,500 or 2,000 mm | 79.2% |
| Start long and add a 600 mm exposure if confidence falls below 90% | 88.8% |
| One exposure at 600 mm | **93.8%** |

The single exposures used equal dose. The conditional strategy used the same maximum budget and less dose on average. This finding applies to the tested specimens and detector geometry. Challenge inference used only the supplied exposure. [Study design](report/V3_TECHNICAL_REPORT.md) · [Numerical results](results/v3/diff/camera_followup.json)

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

A clean checkout reproduced all **92 predictions byte for byte** and passed **69 automated tests**. The default run writes [predictions.csv](predictions.csv) and [per-case diagnostics](local_predictions/). It checks the case IDs, units and valid values before replacing the final CSV. To preserve the checked-in results, append `--out data/replay` to the prediction command.

| Goal | Command from the root |
|---|---|
| Explore a case interactively | `python -m streamlit run dashboard/app.py` |
| Follow the physics in Python | [Eleven tutorial notebooks](notebooks/) and [setup notes](docs/REPRODUCE.md) |

## Explore the repository

[Illustrated walkthrough](report/walkthrough/WALKTHROUGH.md) · [Technical report](report/V3_TECHNICAL_REPORT.md) · [Two-minute narration](presentation/Video_Script.pdf)

| Directory | Contents |
|---|---|
| [temctf](temctf/) | Estimators, microscope bridge, simulation, scoring and uncertainty |
| [scripts](scripts/) | Prediction entry point, validation, ablations and comparison scripts |
| [report](report/) · [figures](figures/) · [results](results/) | Technical evidence, calibration settings, derived benchmark rows and comparisons |
| [tests](tests/) | Lens conventions, analytic derivatives, cache integrity, diffraction, dashboard state and output checks |

[Reproduction and data provenance](docs/REPRODUCE.md) · [Organizer scoring code](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth/score_analysis.py)

**Acknowledgments.** Challenge 1.9 was proposed by Roberto dos Reis, Northwestern University. Advanced-EM provides the simulator, challenge inputs and scoring code under their respective upstream terms. This project contributes the inverse fitting, classification, validation and interpretation workflows.
