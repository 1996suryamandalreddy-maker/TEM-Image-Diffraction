"""Phase 3b: blind-CTF calibration from the CAL split only (leave-one-FIELD-out CV to choose the model), then
uncertainty calibration (kappa, sigma0 for defocus and A1). Writes results/calibration/blind_calibration.json."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import bench, calibration as C, config

rows = bench.load("v2_blind_raw", "cal")
assert rows, "run: python scripts/bench.py v2_blind cal --tag v2_blind_raw --opts '{\"calibrated\": false}'"
cv = {k: C.lofo_cv(rows, k) for k in ("none", "constant", "linear", "physical", "nonlinear")}
for k, v in cv.items():
    print(k, v)
# choose the simplest model whose CV RMSE is within 2 % of the best (parsimony)
best = min(v["rmse"] for v in cv.values())
choice = next(k for k in ("none", "constant", "linear", "physical", "nonlinear") if cv[k]["rmse"] <= 1.02 * best)
model = C.fit_model(rows, choice)
print("chosen:", choice, model if choice != "nonlinear" else "")
# uncertainty: df
sd = C.calibrate_sigma(rows, model)
# A1: same procedure on the astigmatism errors
eA = np.array([float(r["astigmatism_nm"]) - float(r["true_A"]) for r in rows])
sA = np.array([float(r["sigma_A"]) for r in rows])
bestA = None
for s0 in np.linspace(0, 0.5, 51):
    for kappa in np.linspace(0.5, 20, 196):
        z = np.abs(eA) / np.sqrt((kappa * sA) ** 2 + s0**2)
        loss = ((z < 1).mean() - 0.6827) ** 2 + ((z < 1.96).mean() - 0.9545) ** 2
        if bestA is None or loss < bestA[0]:
            bestA = (loss, kappa, s0, (z < 1).mean(), (z < 1.96).mean())
out = dict(source="results/bench/v2_blind_raw__cal.csv (12 gold-on-carbon CAL fields, 240 images)", cv=cv, chosen=choice,
           model=model if choice != "nonlinear" else {"kind": "nonlinear (not serialised)"},
           df_bias_nm=float(model["beta"][0]) if choice == "constant" else 0.0,
           kappa=sd["kappa"], sigma0_nm=sd["sigma0"], cal_cov68_df=sd["cal_cov68"], cal_cov95_df=sd["cal_cov95"],
           kappa_A=round(float(bestA[1]), 3), sigma0_A_nm=round(float(bestA[2]), 3), cal_cov68_A=round(float(bestA[3]), 3),
           cal_cov95_A=round(float(bestA[4]), 3),
           note="Bias is physical (strong-phase / absorption non-linearity, results/bias_physics): it is specimen dependent "
                "(-0.4 nm graphene ... -1.5 nm 50 nm carbon); this calibration is valid for gold on ~15 nm carbon.")
if choice != "constant":
    out["model"] = model
C.save(config.RESULTS / "calibration" / "blind_calibration.json", out)
print(json.dumps({k: v for k, v in out.items() if k not in ("cv",)}, indent=1, default=str))
