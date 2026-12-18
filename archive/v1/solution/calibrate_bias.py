"""Calibrate the blind fitter's defocus bias on the labelled validation set (other specimen fields)."""
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs/val_blind_v2.csv")))
e = np.array([float(r["defocus_nm"]) - float(r["true_df"]) for r in rows])
df = np.array([float(r["true_df"]) for r in rows]); A = np.array([float(r["true_A"]) for r in rows])
ok = np.abs(e - np.median(e)) < 5  # exclude gross failures
X = np.c_[np.ones(ok.sum()), df[ok], A[ok]]
coef, *_ = np.linalg.lstsq(X, e[ok], rcond=None)
res = e[ok] - X @ coef
out = {"df_bias_nm": float(np.median(e[ok])), "mean": float(e[ok].mean()), "std": float(e[ok].std()), "n": int(ok.sum()),
       "n_outliers": int((~ok).sum()), "linear_fit_[c0,c_df,c_A]": coef.round(5).tolist(), "linear_resid_std": float(res.std()),
       "by_dose": {d: [float(np.median(e[ok][np.array([r['dose'] for r in rows])[ok] == d])), float(e[ok][np.array([r['dose'] for r in rows])[ok] == d].std())] for d in sorted({r['dose'] for r in rows})}}
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT / "runs/blind_bias.json", "w"), indent=1)
