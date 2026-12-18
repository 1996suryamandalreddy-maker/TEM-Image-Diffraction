"""Summarise a diffraction bench CSV: identification accuracy, lattice errors per estimator, by group."""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, scoring

def summ(rows, est="pred_a_A"):
    ok = np.array([r["pred_specimen"] == r["specimen"] for r in rows])
    e = np.array([float(r[est]) - float(r["a_A"]) if r.get(est) not in ("", "nan", None) else np.nan for r in rows])
    ec = e[ok & np.isfinite(e)]
    sc = [scoring.score_diff({"specimen": r["pred_specimen"], "a_A": r[est] if r.get(est) not in ("", "nan") else 0}, {"specimen": r["specimen"], "a_A": r["a_A"]}) for r in rows]
    d = dict(n=len(rows), id_acc=round(float(ok.mean()), 4), score=round(float(np.mean(sc)), 2), score_ci=scoring.boot_ci(sc))
    if len(ec):
        d.update(a_bias=round(float(ec.mean()), 4), a_mae=round(float(np.abs(ec).mean()), 4), a_med=round(float(np.median(np.abs(ec))), 4),
                 a_p95=round(float(np.percentile(np.abs(ec), 95)), 4), a_max=round(float(np.abs(ec).max()), 4))
    s = np.array([float(r.get("pred_sigma_a") or "nan") for r in rows])
    m = ok & np.isfinite(e) & np.isfinite(s) & (s > 0)
    if est == "pred_a_A" and m.any():
        z = np.abs(e[m] / s[m]); d.update(cov68=round(float((z < 1).mean()), 3), cov95=round(float((z < 1.96).mean()), 3))
    return d

if __name__ == "__main__":
    path = sys.argv[1]; ests = sys.argv[2].split(",") if len(sys.argv) > 2 else ["pred_a_A"]
    rows = list(csv.DictReader(open(path)))
    sig = json.load(open(config.RESULTS / "diff_field_signal.json"))
    for r in rows:
        v = sig[r["field"]]
        r["signal"] = "strong" if (v["C"] > 1000 or v["C_over_ref"] >= 2.5) else "weak (no clear Bragg signal)"
    for est in ests:
        if est not in rows[0]: continue
        print("==", est, summ(rows, est))
        for key in ("signal", "specimen", "L_mm", "dose", "kind"):
            for g in sorted({r[key] for r in rows}):
                sub = [r for r in rows if r[key] == g]
                print(f"   {key}={g}", summ(sub, est))
        strong = [r for r in rows if r["signal"] == "strong"]
        for key in ("specimen", "L_mm"):
            for g in sorted({r[key] for r in strong}):
                print(f"   strong & {key}={g}", summ([r for r in strong if r[key] == g], est))
