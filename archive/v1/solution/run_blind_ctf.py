"""Blind CTF fitter on every part-A case -> runs/blind_ctf_challenge.csv.
DF_BIAS_NM: defocus bias of the Thon-ring model on gold-on-carbon, calibrated on twin simulations of other specimen
fields (runs/val, see calibrate_bias.py); subtracted from the raw estimate."""
import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from blind_ctf import BlindCTF
ROOT = Path(__file__).resolve().parents[1]
D = ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth/data"
cal = json.load(open(ROOT / "runs/blind_bias.json")) if (ROOT / "runs/blind_bias.json").exists() else {"df_bias_nm": 0.0}
B = BlindCTF()
rows = []
for c in csv.DictReader(open(D / "cases.csv")):
    if c["part"] != "ctf": continue
    t = time.time()
    r = B.fit(np.load(D / c["file"])["image"], )
    raw = r["defocus_nm"]
    r["defocus_nm"] = raw - cal["df_bias_nm"]
    rows.append(dict(case=c["case"], dose=c["counts_per_px"], raw_defocus_nm=round(raw, 3), **{k: round(v, 4) for k, v in r.items()}, sec=round(time.time() - t, 1)))
    print(rows[-1], flush=True)
with open(ROOT / "runs/blind_ctf_challenge.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
