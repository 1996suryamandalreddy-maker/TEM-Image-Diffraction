"""Quick check: V2 blind diffraction on the 32 challenge patterns vs the twin's estimates (PSEUDO-truth, not truth)."""
import sys, csv, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import diffraction as D, config, scoring
C = [r for r in csv.DictReader(open(config.CASES_CSV)) if r["part"] == "diffraction"]
_t = config.V1 / "runs/twin_diff.csv"      # optional comparison only (set TEMCTF_V1); agreement is not accuracy
if not _t.exists():
    sys.exit(f"optional V1 comparison: {_t} not found (set TEMCTF_V1 to V1's folder)")
T = {r["case"]: r for r in csv.DictReader(open(_t))}
t0 = time.time(); S = []
for c in C:
    y = np.load(config.DATA / c["file"])["pattern"].astype(float)
    r = D.analyze(y, float(c["k_per_px_invA"])); t = T[c["case"]]
    sc = scoring.score_diff(r, t); S.append(sc)
    print("OK " if r["specimen"] == t["specimen"] else "BAD", c["case"], c["counts_per_px"], c["camera_length_mm"], t["specimen"], r["specimen"],
          "%.4f (%+.4f) sig %.4f p %.3f n %d score %.1f %s" % (r["a_A"], r["a_A"] - float(t["a_A"]), r["sigma_a"], r["prob"], r["n_indexed"], sc, r["flag"]))
print("mean score vs twin pseudo-truth %.2f  (%.1fs)" % (np.mean(S), time.time() - t0))
