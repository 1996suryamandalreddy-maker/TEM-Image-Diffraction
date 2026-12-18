"""Run a CTF method on the labelled validation set and score it with the official scorer."""
import csv, sys, time, json, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth"))
from score_analysis import case_score

def run(method, val=ROOT / "runs/val", limit=None, every=1, out_csv=None, **kw):
    cases = [c for c in csv.DictReader(open(val / "cases.csv"))][::every][:limit]
    T = {r["case"]: r for r in csv.DictReader(open(val / "truth.csv"))}
    rows = []
    for c in cases:
        y = np.load(val / c["file"])["image"]
        t0 = time.time()
        r = method(y, c)
        r = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        s = case_score({k: str(v) for k, v in r.items()}, T[c["case"]])
        t = T[c["case"]]
        rows.append(dict(case=c["case"], dose=c["counts_per_px"], true_df=t["defocus_nm"], true_A=t["astigmatism_nm"], true_ang=t["astigmatism_deg"],
                         **{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, score=round(s, 1), sec=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
    by = {}
    for r in rows: by.setdefault(r["dose"], []).append(r["score"])
    summ = {k: round(float(np.mean(v)), 1) for k, v in by.items()}
    summ["all"] = round(float(np.mean([r["score"] for r in rows])), 1)
    print(json.dumps(summ))
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows, summ
