"""V3 diffraction calibration on the CALIBRATION splits only (V3 cal parents + V2-archive cal fields).

Fits, with the frozen method options (results/v3/diff/frozen_choice.json):
  temperature  T of softmax(log evidence / T): minimises the multi-class NLL (temctf.stats.fit_temperature)
  lattice      per material: bias (median error) and kappa (sigma inflation for 68 % coverage of |error - bias| / sigma)
               on correctly identified patterns with a finite sigma; also by camera length for the record
  quality      edges of the deployable quality class (crystal evidence ratio, observed pixels only): 'none' below 0
               (no better than random spot positions), 'good' from the lowest edge with calibration accuracy >= 0.99
  sigma_fallback  68th percentile |error| of the likelihood-MAP lattice when no spot pair could be indexed
Writes results/v3/diff/calibration.json. Never reads validation or fresh test rows.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, diffbench3 as B, provenance as pv, stats

OUT = config.RESULTS / "v3" / "diff"
NAMES = ["au", "si", "sto"]

if __name__ == "__main__":
    froz = json.load(open(OUT / "frozen_choice.json"))
    opts = froz["opts"]
    R = B.run("v3", "v3", "cal", tag="cal_frozen", opts=opts) + B.run("v3", "v2archive", "cal", tag="cal_frozen", opts=opts)
    y = np.array([NAMES.index(r["specimen"]) for r in R])
    L = np.array([[float(r[f"pred_logev_{s}"]) for s in NAMES] for r in R])
    T, nll = stats.fit_temperature(L, y)
    ok = np.array([r["pred_specimen"] == r["specimen"] for r in R])
    lat = {}
    for sp in NAMES:
        S = [r for r, o in zip(R, ok) if o and r["specimen"] == sp]
        e = np.array([float(r["pred_a_raw"]) - float(r["a_A"]) for r in S])
        s = np.array([float(r["pred_sigma_a"]) for r in S])          # uncalibrated sigma (cal run uses no calibration)
        v = np.isfinite(s) & (s > 0) & np.isfinite(e)
        b = float(np.median(e[v])) if v.any() else 0.0
        z = np.abs(e[v] - b) / s[v]
        kap = float(max(1.0, np.percentile(z, 68.27))) if v.sum() > 5 else 1.0
        byL = {L_: round(float(np.median([float(r["pred_a_raw"]) - float(r["a_A"]) for r in S if r["L_mm"] == L_])), 5)
               for L_ in sorted({r["L_mm"] for r in S}, key=float)}
        fb = np.array([abs(float(r["pred_a_map"]) - float(r["a_A"])) for r in S if int(r["pred_n_indexed"]) == 0
                       or r["pred_sigma_a"] in ("", "nan")])
        sfb = float(np.percentile(fb, 68.27)) if len(fb) >= 5 else 0.03
        lat[sp] = dict(bias_A=round(b, 5), kappa=round(kap, 3), n=int(v.sum()), n_missing_sigma=int((~v).sum()),
                       sigma_fallback=round(sfb, 4), n_fallback=int(len(fb)),
                       sd_after_bias=round(float(np.std(e[v] - b)), 5), bias_by_L=byL)
    lr = np.array([float(r["pred_crystal_lr"]) for r in R])
    edges = np.unique(np.round(np.percentile(lr, np.linspace(2, 98, 49)), 2))
    # 'none': the best crystal explains the spots no better than random positions (log evidence ratio < 0, by
    # definition); 'good': lowest edge at and above which calibration accuracy >= 0.99 (at least 30 patterns)
    none = 0.0
    good = next((float(e) for e in sorted(edges) if e > 0 and (lr >= e).sum() >= 30 and ok[lr >= e].mean() >= 0.99), float(edges[-1]))
    cal = dict(source="calibration splits only: V3 cal parents + V2-archive cal fields", n=len(R),
               n_groups=len({r["group"] for r in R}), temperature=round(T, 4), nll_at_T=round(nll, 4),
               lattice=lat, quality_edges=[none, good],
               quality_accuracy={"none": round(float(ok[lr < none].mean()), 3) if (lr < none).any() else None,
                                 "weak": round(float(ok[(lr >= none) & (lr < good)].mean()), 3) if ((lr >= none) & (lr < good)).any() else None,
                                 "good": round(float(ok[lr >= good].mean()), 3) if (lr >= good).any() else None},
               opts=opts)
    pv.write_json(OUT / "calibration.json", cal)
    print(json.dumps({k: v for k, v in cal.items() if k != "opts"}, indent=1))
