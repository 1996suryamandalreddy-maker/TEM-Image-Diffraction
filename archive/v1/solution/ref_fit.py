"""Run TEM-view's reference CTF fitter on every part-A case -> runs/ref_predictions.csv"""
import csv, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from simgen import tem, np, ROOT
D = ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth/data"
t = tem()
out = []
for c in csv.DictReader(open(D / "cases.csv")):
    if c["part"] != "ctf": continue
    img = np.load(D / c["file"])["image"]
    r = t.fit_ctf_image(img, float(c["pixel_A"]), float(c["kV"]), float(c["Cs_mm"]))
    out.append({"case": c["case"], "dose": c["counts_per_px"], **r})
(ROOT / "runs").mkdir(exist_ok=True)
with open(ROOT / "runs/ref_predictions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
for o in out: print(o)
