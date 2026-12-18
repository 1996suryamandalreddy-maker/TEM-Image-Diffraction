"""Calibrate the blind lattice estimator on the CAL split (strong-signal fields only): per-specimen bias (median error)
and sigma inflation kappa (68 % coverage). Writes results/calibration/diff_calibration.json; never touches test."""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config

sig = json.load(open(config.RESULTS / "diff_field_signal.json"))
R = [r for r in csv.DictReader(open(config.RESULTS / "bench/v2_blind__diff_cal.csv"))]
R = [r for r in R if (sig[r["field"]]["C"] > 1000 or sig[r["field"]]["C_over_ref"] >= 2.5) and r["pred_specimen"] == r["specimen"]]
cal = {"source": "v2_blind__diff_cal.csv, strong-signal fields, correctly identified", "bias_A": {}, "kappa": {}, "n": {}}
for sp in ("au", "si", "sto"):
    S = [r for r in R if r["specimen"] == sp]
    e = np.array([float(r["pred_a_v1ls"]) - float(r["a_A"]) for r in S])
    s = np.array([float(r["pred_sigma_v1ls"]) for r in S])
    b = float(np.median(e))
    ok = np.isfinite(s) & (s > 0)
    z = np.abs(e[ok] - b) / s[ok]
    kappa = float(np.percentile(z, 68.27))
    cal["bias_A"][sp] = round(b, 5); cal["kappa"][sp] = round(max(kappa, 1.0), 3); cal["n"][sp] = len(S)
    print(sp, len(S), "bias %.5f  kappa %.2f  sd(e) %.5f" % (b, kappa, (e - b).std()))
(config.RESULTS / "calibration").mkdir(parents=True, exist_ok=True)
json.dump(cal, open(config.RESULTS / "calibration/diff_calibration.json", "w"), indent=1)
