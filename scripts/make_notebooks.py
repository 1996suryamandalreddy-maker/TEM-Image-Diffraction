"""Build the eleven tutorial notebooks (notebooks/*.ipynb) from cell lists; execute them with (project environment):
    .venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace notebooks/*.ipynb
Every notebook starts with a setup cell that works locally (DEMO = True keeps each run to a minute)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = '''# Setup: run prepare.py from the repository root before opening Jupyter.
import sys, os
from pathlib import Path
DEMO = True        # lightweight mode: few cases, small grids
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib.pyplot as plt
from temctf import config
plt.rcParams["figure.dpi"] = 90
print("V3 root:", ROOT, "| challenge data:", config.DATA.exists())'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


BOOKS = {
"01_dataset_and_npz": [
    md("# 1 · The dataset: cases.csv and the .npz files\nThe challenge has **60 CTF images** (Part A) and **32 diffraction patterns** (Part B). "
       "Each case is one `.npz` file; `cases.csv` lists its calibration and dose. Truth is held by the organisers."),
    code(SETUP),
    code('''import csv
C = list(csv.DictReader(open(config.CASES_CSV)))
print(len(C), "cases;", sum(c["part"] == "ctf" for c in C), "CTF,", sum(c["part"] == "diffraction" for c in C), "diffraction")
C[0], C[-1]'''),
    md("An `.npz` is a zipped set of NumPy arrays. CTF files hold `image` (224 x 224 counts or noise-free intensity); "
       "diffraction files hold `pattern` (256 x 256)."),
    code('''z = np.load(config.DATA / C[0]["file"]); print(z.files, z["image"].shape, z["image"].dtype)
d = np.load(config.DATA / C[-1]["file"]); print(d.files, d["pattern"].shape)
fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
ax[0].imshow(z["image"], cmap="gray"); ax[0].set_title(C[0]["case"] + " (dose %s e/px)" % C[0]["counts_per_px"])
ax[1].imshow(np.log1p(d["pattern"] / d["pattern"].mean()), cmap="magma"); ax[1].set_title(C[-1]["case"] + " (log)")
for a in ax: a.axis("off")'''),
    md("**Dose** = mean electrons per pixel. At 50 e/px the shot noise is ~14 %; 'noise-free' images are the raw intensity. "
       "The pixel size (0.892857 Å) and the diffraction calibration `k_per_px_invA` are given per case."),
    code('''from collections import Counter
Counter((c["part"], c["counts_per_px"]) for c in C)'''),
],
"02_ctf_physics": [
    md("# 2 · CTF physics: defocus, astigmatism, Cs, envelopes\nThe objective lens adds the phase "
       "$\\chi(k,\\phi)=\\pi\\lambda k^2[\\Delta f + A_1\\cos 2(\\phi-\\phi_A)] + \\tfrac12\\pi C_s\\lambda^3k^4$. "
       "A weak-phase specimen's contrast at frequency $k$ is multiplied by $\\sin\\chi$: the **CTF**."),
    code(SETUP),
    code('''from temctf import physics
lam = physics.wavelength_A(200); print("lambda = %.5f A" % lam)
k = np.linspace(0, 0.6, 800)
for df in (-30, -80, -150):
    chi = physics.chi_cart(k**2, 0 * k, lam, df, 0, 0, 1.2e7)
    plt.plot(k, np.sin(chi) * physics.envelope_temporal(k**2, lam, physics.focal_spread_A(200)), label=f"df = {df} nm")
plt.xlabel("k (1/A)"); plt.ylabel("CTF"); plt.legend(); plt.title("more underfocus -> more rings at low k")'''),
    md("**Astigmatism** in Cartesian form: $A_x=A_1\\cos2\\phi_A$, $A_y=A_1\\sin2\\phi_A$. The axis is periodic in 180°, "
       "and it is undefined when $A_1\\to0$: the fitter works in $(A_x, A_y)$, which is smooth there."),
    code('''from temctf.physics import polar_to_cart, cart_to_polar
kx = np.linspace(-0.5, 0.5, 300); KX, KY = np.meshgrid(kx, kx)
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (A, ang) in zip(ax, [(0, 0), (15, 30), (40, 120)]):
    Ax, Ay = polar_to_cart(A, ang)
    chi = physics.chi_cart(KX**2 + KY**2, np.arctan2(KY, KX), lam, -80, Ax, Ay, 1.2e7)
    a.imshow(np.sin(chi) ** 2, cmap="gray"); a.set_title(f"A1 = {A} nm, axis {ang} deg"); a.axis("off")
print(cart_to_polar(*polar_to_cart(5, 190)))   # (5, 10): an axis is defined modulo 180 deg'''),
],
"03_power_spectrum": [
    md("# 3 · From an image to a power spectrum\nThon rings live in $|FFT|^2$. A single periodogram is very noisy; "
       "**Welch averaging** (overlapping windowed tiles) trades resolution for variance. Gold particles add **Bragg spots** "
       "that must be masked, or they capture the fit (ablation: score 98 → 17 without the mask)."),
    code(SETUP),
    code('''import csv
from temctf.spectrum import welch_spectrum, SpectrumGrid
C = [c for c in csv.DictReader(open(config.CASES_CSV)) if c["part"] == "ctf"]
img = np.load(config.DATA / C[20]["file"])["image"].astype(float)
P1 = np.abs(np.fft.fft2(img - img.mean()))**2
Pw, m = welch_spectrum(img, tile=160, stride=16)
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(np.log(np.fft.fftshift(P1) + 1), cmap="viridis"); ax[0].set_title("single periodogram")
ax[1].imshow(np.log(np.fft.fftshift(Pw)), cmap="viridis"); ax[1].set_title(f"Welch, {m} tiles of 160 px")
for a in ax: a.axis("off")'''),
    code('''G = SpectrumGrid(160, config.PIXEL_A, 0.07, 0.54)
P = Pw[G.sel]; Pm, bad = G.mask_spots(P, 6.0)
print("masked Bragg-spot pixels: %.2f %%" % (100 * bad.mean()))
b = G.radial_background(Pm)
plt.figure(figsize=(7, 3.5)); o = np.argsort(G.k)
plt.semilogy(G.k[o], Pm[o], ",", alpha=0.3); plt.semilogy(G.k[o], b[o], "r"); plt.xlabel("k (1/A)"); plt.title("spectrum and smooth background b(k)")'''),
],
"04_blind_ctf_fit": [
    md("# 4 · The blind CTF fit (no specimen knowledge)\nModel: $S(k,\\phi)=b(k)+a(k)\\sin^2\\chi$ with spline $a,b$ solved "
       "linearly for each trial optics. A dense BLAS grid finds candidates, then a trust-region least-squares refinement "
       "in $(\\Delta f, A_x, A_y)$. Uncertainties come from the Jacobian, inflated by a factor calibrated on independent data."),
    code(SETUP),
    code('''import csv
from temctf.methods import V2Blind
C = [c for c in csv.DictReader(open(config.CASES_CSV)) if c["part"] == "ctf"]
B = V2Blind()
for c in C[:3] if DEMO else C:
    img = np.load(config.DATA / c["file"])["image"]
    r = B(img, {})
    print(c["case"], "dose", c["counts_per_px"], "| df = %.2f +- %.2f nm, A1 = %.2f +- %.2f nm, axis = %.1f +- %.1f deg (%.1f s)" % (
        r["defocus_nm"], r["sigma_df"], r["astigmatism_nm"], r["sigma_A"], r["astigmatism_deg"], r["sigma_ang"], r["sec"]))'''),
    code('''Pm, Mm = B.B.model_spectrum_2d(img, r["raw_defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"])
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(np.log(Pm), cmap="viridis"); ax[0].set_title("measured (fit annulus)")
ax[1].imshow(np.log(Mm), cmap="viridis"); ax[1].set_title("fitted model")
for a in ax: a.axis("off")'''),
    md("The raw blind defocus is biased by about −1.1 nm on gold/carbon. Notebook 7 shows that this is physics "
       "(strong-phase / absorption non-linearity), and how it is calibrated."),
],
"05_digital_twin": [
    md("# 5 · The digital twin: the simulator as a likelihood\nTEM-view computes the specimen exit wave; the image is "
       "$|\\mathrm{IFFT}[\\Psi\\, E_t E_s e^{-i\\chi}]|^2$. With the exit wave dumped once, every image costs one FFT. "
       "Fitting maximises the **Poisson likelihood** with Fisher scoring, using the analytic derivative of the image."),
    code(SETUP),
    code('''from temctf.twin import TwinField, fit_local
from temctf.physics import polar_to_cart
F = TwinField.from_dump(config.CACHE / "test_dump", "tem_0_0")
truth = (-87.3, *polar_to_cart(23.1, 141.0))
I = F.image(*truth); y = np.random.default_rng(0).poisson(I / I.mean() * 50).astype(float)
r = fit_local(F, y, (truth[0] + 3, truth[1] - 2, truth[2] + 2))
print("iterations", r.iterations, "| df %.4f (true %.1f)  A %.4f  axis %.3f  chi2/px %.4f" % (r.defocus_nm, truth[0], r.astigmatism_nm, r.astigmatism_deg, r.chi2_red))
print("Cramer-Rao 1-sigma (df, A1, axis):", np.round(r.sigmas(), 4))'''),
    code('''s = y.mean() / I.mean()
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(y, cmap="gray"); ax[0].set_title("data (50 e/px)")
ax[1].imshow(F.image(r.defocus_nm, r.Ax_nm, r.Ay_nm), cmap="gray"); ax[1].set_title("twin at the fit")
ax[2].imshow((y - s * I) / np.sqrt(s * I), cmap="RdBu"); ax[2].set_title("Pearson residual")
for a in ax: a.axis("off")'''),
    md("The twin needs the **same specimen field**. Notebook 6 tests that assumption before trusting the twin."),
],
"06_hybrid_and_stage": [
    md("# 6 · Hybrid workflow and the specimen-compatibility test\nBlind estimate → is the image a view of the twin's field? "
       "(low-passed correlation vs. other fields, a z-score) → twin refinement → residual check → fallback to blind."),
    code(SETUP),
    code('''import json
p = ROOT / "results" / "stage_verify.json"
if p.exists():
    R = json.load(open(p))
    names = list(R[0]["z"])
    for g in names:
        z = np.array([r["z"][g] for r in R]); print(f"{g:24s} median z {np.median(z):8.1f}   compatible {np.mean(z >= 8):.2f}")
else:
    print("run scripts/s09_stage_verify.py first")'''),
    md("A 0.1 nm stage error already destroys the correlation: TEM-view regenerates the specimen at every position. "
       "So the twin is usable only for the exact field, and the compatibility test is what makes the hybrid safe."),
    code('''from temctf.methods import HybridMethod
import csv
c = [c for c in csv.DictReader(open(config.CASES_CSV)) if c["part"] == "ctf"][16]
img = np.load(config.DATA / c["file"])["image"]
h = HybridMethod()(img, {"field": "ch_0_0", "dose": c["counts_per_px"]})
{k: h[k] for k in ("selected", "reason", "compat_z", "defocus_nm", "sigma_df", "astigmatism_nm", "astigmatism_deg", "chi2_red", "sec")}'''),
],
"07_bias_and_calibration": [
    md("# 7 · Why the blind fit is biased, and how it is calibrated\nControlled objects built from the simulator's projected "
       "potential separate the causes. An ideal weak-phase object gives no bias; TEM-view's non-linear transmission "
       "(phase saturation, absorption) shifts the Thon-ring zeros."),
    code(SETUP),
    code('''import json
B = json.load(open(ROOT / "results/bias_physics/bias_physics.json"))["summary"]
names = list(B); v = [B[n]["df_bias"] for n in names]; e = [B[n]["df_sd"] for n in names]
plt.figure(figsize=(8, 5)); plt.barh(names, v, xerr=e); plt.axvline(0, color="k", lw=0.5)
plt.xlabel("blind defocus bias (nm), noise-free"); plt.tight_layout()'''),
    code('''cal = json.load(open(ROOT / "results/calibration/blind_calibration.json"))
for k, v in cal["cv"].items(): print(f"{k:10s} leave-one-field-out RMSE {v['rmse']:.3f} nm")
print("chosen:", cal["chosen"], "| sigma inflation kappa =", cal["kappa"], "| floor", cal["sigma0_nm"], "nm")'''),
    md("**Transfer caveat:** the bias depends on the specimen (graphene −0.4 nm … 50 nm carbon −1.5 nm). The calibration "
       "is valid for gold on ~15 nm carbon; for experimental data measure it on your own microscope."),
],
"08_diffraction": [
    md("# 8 · Diffraction: which crystal, and its lattice parameter\nCentre by centrosymmetry → Bragg spots → Friedel pairs "
       "→ index $|g|=\\sqrt{N}/a$ with extinction rules (fcc Au, diamond Si, primitive-cubic SrTiO₃) → robust least squares.\n\n"
       "**V3:** each spot is first compared with the speckle at the same radius (ring contrast); only spots clearly above "
       "the speckle count. Each material then explains the spot radii with its own expected ring strengths (structure "
       "factor, multiplicity, detector coverage) against a 'no crystal' alternative. Gold's rings are a subset of SrTiO₃'s "
       "when a ≈ 4.0 Å, so 'explains the most spots' (V2) favoured SrTiO₃; comparing *expected* ring strengths does not."),
    code(SETUP),
    code('''import csv, json
from temctf import diffraction as D, diff3
C = [c for c in csv.DictReader(open(config.CASES_CSV)) if c["part"] == "diffraction"]
fz, cf = ROOT / "results/v3/diff/frozen_choice.json", ROOT / "results/v3/diff/calibration.json"
opts = json.load(open(fz))["opts"] if fz.exists() else None
cal = json.load(open(cf)) if cf.exists() else {}
for c in (C[:4] if DEMO else C):
    y = np.load(config.DATA / c["file"])["pattern"]
    r = diff3.analyze(y, float(c["k_per_px_invA"]), opts, cal); r2 = D.analyze(y, float(c["k_per_px_invA"]))
    print(c["case"], "L", c["camera_length_mm"], "V3 ->", r["specimen"], "p=%.3f" % r["prob"], r["quality"],
          "a = %.4f +- %.4f A" % (r["a_A"], r["sigma_a"]), "| V2 ->", r2["specimen"])'''),
    code('''print("allowed N, fcc:", D.allowed("fcc", 20).astype(int)); print("diamond:", D.allowed("diamond", 20).astype(int))
print("primitive cubic contains every fcc ring -> sto must show its 110 ring (N=2), which fcc can never produce")
c = C[9]; y = np.load(config.DATA / c["file"])["pattern"]; r = D.analyze(y, float(c["k_per_px_invA"]))
plt.figure(figsize=(6, 6)); plt.imshow(np.log1p(y / y.mean()), cmap="magma")
t = np.linspace(0, 2 * np.pi, 200)
for N in D.NS_ALL[r["specimen"]][:6]:
    rr = np.sqrt(N) / r["a_A"] / float(c["k_per_px_invA"]); plt.plot(r["center_col"] + rr * np.cos(t), r["center_row"] + rr * np.sin(t), "c", lw=0.5)
plt.title(f"{c['case']}: {r['specimen']}, a = {r['a_A']:.4f}"); plt.axis("off")'''),
],
"09_ml_branch": [
    md("# 9 · Optional machine learning\nA small CNN maps the normalised spectrum to $(\\Delta f, A_x, A_y)$. Training and "
       "test images come from **different specimen fields** (no leakage). ML is kept only if it measurably helps."),
    code(SETUP),
    code('''import json
p = ROOT / "results/ml/ml_report.json"
if p.exists():
    R = json.load(open(p))
    print("ridge test RMSE (df, Ax, Ay):", R["ridge"]["rmse"])
    for n, v in R["cnn_learning_curve"].items(): print("CNN n_train=%s RMSE" % n, v["rmse"])
    print(json.dumps(R["comparison_on_ctf_test"], indent=1))
else:
    print("run scripts/s11_ml_pilot.py (venv with torch) first")'''),
    md("**Runtime caveat:** the timings inside `ml_report.json` were taken while other benchmarks loaded the CPU. "
       "The clean serial measurement on an idle machine is `results/timing.json`: the ML-guided window makes the blind fit "
       "about 1.5x faster at identical accuracy. ML therefore stays an *optional* accelerator (`V2Blind(ml_guided=True)`), "
       "off by default, because the CNN has only seen TEM-view spectra."),
    code('''import json
t = ROOT / "results/timing.json"
print(json.dumps(json.load(open(t))["runs"], indent=1) if t.exists() else "run scripts/s16_timing.py")'''),
    code('''try:
    from temctf import ml        # optional: needs torch (requirements-ml.txt)
    import csv
    c = [c for c in csv.DictReader(open(config.CASES_CSV)) if c["part"] == "ctf"][5]
    X = ml.features(np.load(config.DATA / c["file"])["image"].astype(float))
    plt.imshow(X, cmap="viridis"); plt.title("CNN input: background-normalised log spectrum (64 x 64)"); plt.axis("off")
except ImportError as e:
    print("optional ML branch not installed:", e)'''),
],
"10_benchmarking": [
    md("# 10 · Benchmarking: how good is each method, honestly?\n**Independent accuracy** = known simulation truth on "
       "held-out specimen fields. Challenge-case comparisons are only agreement between methods."),
    code(SETUP),
    code('''from temctf import bench
for m in ("v1_blind", "v2_blind", "hybrid", "ref"):
    rows = bench.load(m, "test")
    if rows:
        s = bench.summary(rows)["all"]
        print(f"{m:9s} n={s['n']:3d} score {s['score']:.2f} {s['score_ci95']}  df bias {s['df_bias']:+.3f} sd {s['df_sd']:.3f}  A rmse {s['A_rmse']:.3f}  sec {s.get('sec_mean')}")'''),
    code('''import pandas as pd
frames = []
for m in ("v1_blind", "v2_blind", "hybrid"):
    rows = bench.load(m, "test")
    if rows:
        d = pd.DataFrame(rows); d["method"] = m; frames.append(d)
if frames:
    D = pd.concat(frames); D["score"] = D["score"].astype(float)
    D.boxplot(column="score", by=["method"], figsize=(7, 4)); plt.suptitle(""); plt.title("case scores, held-out gold fields")'''),
    code('''import csv, json
p = ROOT / "results" / "summary.json"
print(json.dumps(json.load(open(p)), indent=1)[:3000] if p.exists() else "run scripts/s12_summary.py")'''),
],
"11_v3_walkthrough": [
    md("# 11 · V3 walkthrough: one CTF image and one diffraction pattern, step by step\n"
       "Figures and numbers are produced by `scripts/v3_40_walkthrough.py` (report/walkthrough). Challenge cases have no "
       "truth here: these are explanations of what the software does, not accuracy claims."),
    code(SETUP),
    code('''import json
from IPython.display import Image, display
W = ROOT / "report/walkthrough"
n = json.load(open(W / "walkthrough_numbers.json")) if (W / "walkthrough_numbers.json").exists() else None
print("run scripts/v3_40_walkthrough.py first" if n is None else json.dumps(n["ctf"]["final"], indent=1))'''),
    md("**ctf-000.** Left: the image; right: its single FFT. The Thon rings are hard to see because of shot noise. The Welch "
       "average (many overlapping tiles) makes them visible; the blind fit matches a model of the *lens transfer "
       "function* (sin²χ) times a smooth specimen/envelope term to it. The image FFT is specimen × CTF + noise; the CTF is "
       "the lens alone."),
    code('''for f in ("ctf000_1_image_fft.png", "ctf000_2_welch_model_ctf.png", "ctf000_3_candidates_residuals.png"):
    if (W / f).exists(): display(Image(str(W / f)))'''),
    md("**diff-001.** Spots → ring contrast → Friedel pairs → indexing → competing materials. Worked example: a 220 spot "
       "at radius R px gives g = R·kpp (1/Å), d = 1/g, a = d·√8."),
    code('''if n:
    d = n["diff"]; print(f"R = {d['R220']} px -> g = {d['g220']} 1/A -> d = {d['d220']} A -> a = d*sqrt(8) = {d['a220']} A")
for f in ("diff001_1_spots_rings.png", "diag_patterns.png", "au_sto_error.png"):
    if (W / f).exists(): display(Image(str(W / f)))'''),
],
}

if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    for name, cells in BOOKS.items():
        nb = nbf.v4.new_notebook(); nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, NB / f"{name}.ipynb")
    print(len(BOOKS), "notebooks written to", NB)
