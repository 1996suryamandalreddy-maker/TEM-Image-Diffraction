"""Fit every part-A case with the twin fitter -> runs/twin_ctf.csv (+ residual diagnostics)."""
import csv, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from twin_fit import TwinFitter
ROOT = Path(__file__).resolve().parents[1]
D = ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth/data"
F = TwinFitter()
rows = []
only = set(sys.argv[1:])
for c in csv.DictReader(open(D / "cases.csv")):
    if c["part"] != "ctf" or (only and c["case"] not in only): continue
    y = np.load(D / c["file"])["image"].astype(float)
    nf = c["counts_per_px"] == "noise-free"
    t = time.time()
    r = F.fit(y, poisson=not nf)
    I = F.image(r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"])
    if nf:
        Ic, yc = I - I.mean(), y - y.mean(); s = (Ic * yc).sum() / (Ic * Ic).sum()
        q = float(np.sqrt(((yc - s * Ic) ** 2).mean()) / y.std())  # relative rms residual
    else:
        mu = I * y.sum() / I.sum(); q = float((((y - mu) ** 2) / mu).mean())  # reduced chi2, 1 = Poisson
    row = dict(case=c["case"], dose=c["counts_per_px"], **{k: round(v, 3) for k, v in r.items()}, fit_quality=round(q, 5), sec=round(time.time() - t, 1))
    rows.append(row); print(row, flush=True)
    with open(ROOT / "runs/twin_ctf.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
