# V3 walkthrough: one CTF image and one diffraction pattern, step by step

Generated figures and numbers: `scripts/v3_40_walkthrough.py` → this folder (`walkthrough_numbers.json`).
The challenge cases have **no truth** on this machine: this page explains what the software does with them; it does not
claim accuracy. Accuracy comes only from the simulated validation sets (see `../V3_TECHNICAL_REPORT.md`).

---

## Part A — ctf-000 (200 kV, Cs 1.2 mm, 0.8929 Å/px, dose 50 counts/px)

### 1. The file
`ctf-000.npz` holds one array `image`, 224 × 224 pixels of electron counts. Mean 50 counts/px, so the shot noise per
pixel is about √50 ≈ 7 counts (14 %).

![image and FFT](ctf000_1_image_fft.png)

### 2. Image FFT versus lens transfer function
* **Right panel above: FFT of the image.** It is (specimen spectrum) × (CTF of the lens) + noise. With a single
  noisy image the Thon rings are hardly visible.
* **Welch spectrum** (left half below): the image is cut into overlapping tiles and their power spectra are
  averaged. The rings now show. The blind fit models this as background(k) + envelope(k) · sin²χ(k, φ) and searches
  defocus Δf and the two astigmatism components until the model's rings match (right half of the left panel).
* **Lens transfer function** (right panel below): sin²χ along the long and short astigmatism directions,
  χ = π λ k² Δf_eff + ½ π Cs λ³ k⁴, Δf_eff = Δf ± A₁. This is a property of the lens only; the specimen and the dose
  decide how well its rings can be seen.

![Welch spectrum, model and CTF](ctf000_2_welch_model_ctf.png)

Blind result: Δf = −25.35 nm (±0.14), A₁ = 12.04 nm (±0.22), axis 122.3° (±0.5°).

### 3. Digital twin: candidate images and the fit criterion
The specimen at TEM-view stage (0, 0) is known to the simulator, so the twin can compute the full image for any optics
and compare it pixel by pixel with the data (Poisson likelihood; "deviance per pixel" ≈ 1 means "the differences are
pure shot noise").

| candidate | Δf (nm) | A₁ (nm) | axis (°) | deviance / px |
|---|---|---|---|---|
| **final fit** | −25.18 | 11.90 | 121.7 | **1.005** |
| defocus +5 nm | −20.18 | 11.90 | 121.7 | 2.418 |
| axis +45° | −25.18 | 11.90 | 166.7 | 6.769 |
| no astigmatism | −25.18 | 0 | 0 | 4.543 |

![Predicted transfer power and full-image fit scores](../../figures/lens/settings.png)

The first panel shows the fitted lens. The other panels each change one setting. Bright rings mark frequencies with high predicted transfer power. The scores come from the full image, with lower scores indicating a better match.

![Sensitivity of the local fit to defocus and axis changes](../../figures/lens/minimum.png)

The 3,721 trials above vary defocus and axis around the fitted values with astigmatism magnitude fixed. [Reproduce the study](../../scripts/lens_study.py).

### 4. Route taken (V3 hybrid, frozen choice `hybrid_v3`, registration on, blur model off)
* Compatibility of the field with the image: z = 88 (threshold 8) → the field is the right one.
* Registration found no lateral offset (0, 0 Å).
* Twin refinement: χ²/px = 1.001, inside the noise band → **twin result accepted**:
  Δf = −25.18 nm (±0.02), A₁ = 11.90 nm (±0.03), axis 121.7° (±0.06°).
* Had the residuals not matched shot noise, the blind result would have been kept (the image is not forced onto the twin).

---

## Part B — diff-001 (L = 600 mm, dose 50, kpp = 0.01142205 Å⁻¹/px)

### 1. Camera constant
kpp = 44 / (L λ) / 256 = 44 / (600 mm × 0.02507942 Å) / 256 = 0.01142205 Å⁻¹ per pixel (identical to `cases.csv`).

### 2. Centre, spots, speckle contrast
Centre (127.49, 127.50) px from centrosymmetry, refined with Friedel-pair midpoints. The peak finder returns 101
candidates; 36 form Friedel pairs. V3 compares each with the median intensity on its own ring: only 23 are at least
4× the local speckle (green); the red ones near the centre are carbon speckle that V2 partly counted as Bragg spots.

![spots and competing rings](diff001_1_spots_rings.png)

### 3. Indexing — worked example (gold 220)
Two used spots sit at R = 60.65 px (mean):

g = R · kpp = 60.65 × 0.01142205 = 0.69275 Å⁻¹
d = 1/g = 1.4435 Å
a = d · √(h² + k² + l²) = 1.4435 × √8 = **4.083 Å** (220 reflection of fcc gold)

Every used spot is indexed the same way (N = (g·a)²); unmatched or loosely matched peaks (relative error > 1 %) are
listed in `walkthrough_numbers.json` → `diff.unmatched` (three peaks, at 1.0–1.8 %, all still nearest to Au 111/220).

### 4. Competing materials
Log evidence (how well each model explains the 12 observations): **Au 8.73**, no-crystal −5.78, Si −6.39,
SrTiO₃ −7.47. SrTiO₃'s best ring set (orange, right panel) misses most spots and predicts strong 100/110 rings that
are absent. Result: **gold, p = 1.00, quality `good`**, a = 4.0788 Å ± 0.0031 (bias-corrected least squares over
all indexed spots; the single 220 estimate above is 4.083 Å). V2 also said gold (p 0.94, a 4.0787 Å).

### 5. Diagnostic patterns (no truth; behaviour only)

![diagnostic patterns](diag_patterns.png)

| case | L (mm) | dose | V3 | p | quality | used spots | V3 a (Å) | V2 | V2 p |
|---|---|---|---|---|---|---|---|---|---|
| diff-009 | 1500 | 200 | au | 1.00 | weak | 18 | 4.068 | au | 0.61 |
| diff-015 | 2000 | 200 | au | 0.99 | weak | 33 | 4.077 | au | 0.41 |
| diff-016 | 2000 | 1000 | au | 1.00 | weak | 33 | 4.098 | au | 0.41 |
| diff-025 | 2000 | noise-free | si | 1.00 | weak | 36 | 5.447 | si | 0.65 |
| diff-030 | 1500 | noise-free | sto | 0.69 | weak | 56 | 3.904 | sto | 0.86 |

All five are flagged `weak`: at L = 1500–2000 mm only the first one or two rings fit on the detector, so the lattice
parameter rests on very few reflections ("lattice parameter poorly determined" for 009/015/016). V2 and V3 agree on
the material for all five; that is agreement, not accuracy.

### 6. A labelled gold → SrTiO₃ error (simulated, truth known: V2-archive TEST split)
V2 called 185 gold test patterns SrTiO₃; V3 calls 153 of them gold. Two examples (L = 1500 mm, dose 50, true gold
a = 4.078 Å):

![Au to STO error](au_sto_error.png)

* d-00512: V2 → SrTiO₃ (p 0.45); V3 → gold but only p 0.58 and quality **none** (evidence ratio −0.3).
* d-00752: V2 → SrTiO₃ (p 0.39); V3 → SrTiO₃ (p 0.39), quality **none**.

Neither pattern shows a gold spot above the speckle: no method can identify the material from it. V3's honest
answer is the `none` quality flag (its calibrated accuracy in that class is about 50 %); V2 had no such warning.
