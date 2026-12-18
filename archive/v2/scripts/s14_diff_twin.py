"""Independent validation of the TWIN diffraction method (V1 analysis-by-synthesis, re-implemented on V2 fields).

Why this is not self-comparison: the twin template of every specimen is the field dumped at 293 K; the test patterns are
the SAME positions/thicknesses dumped at 650 K and 1000 K, where TEM-view's thermal expansion changes the lattice
(eps = alpha * dT) and the specimen's thermal factors. The twin must recover a = s * a0 and the specimen from a template
that does not equal the data. Rows at 293 K (template == data) and XYZ crystals (no separate template) are excluded.

Candidate templates: the true specimen's 293 K template at the imaged position, and for the two other specimens their
293 K template at their first TEST position with the same thickness (the challenge's twin has all three specimens at the
challenge stage position, so this is if anything harder for the wrong candidates to lose than in the challenge).
Output: results/bench/twin__diff_test.csv and a summary printed / saved to results/diff_twin_validation.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import minimize_scalar
from temctf import config, scoring
from temctf.datasets import FIELDS_DIFF
from temctf.diffbench import render
from temctf.diffraction import render_detector
from temctf.simulate import load

A0 = {"au": 4.078, "si": 5.431, "sto": 3.905}
_T = {}


def template(fid):
    if fid not in _T:
        m, a = load(FIELDS_DIFF, fid)
        _T[fid] = (m, a["I"].astype(np.float64))
    return _T[fid]


def nll(y, R):
    R = np.maximum(R, 1e-12)
    c = y.sum() / R.sum()
    mu = c * R
    return float((mu - y * np.log(mu)).sum())


def fit_scale(y, fid, kpp):
    m, I = template(fid)
    f = lambda s: nll(y, render_detector(I, m["dk"], kpp * s))
    grid = np.arange(0.975, 1.0251, 0.001)
    v = [f(s) for s in grid]
    i = int(np.argmin(v))
    r = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded",
                        options={"xatol": 1e-7})
    return float(r.x), float(r.fun)


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(config.CACHE / "datasets/diff.csv"))
            if r["split"] == "test" and r["kind"] == "simulator" and not r["field"].split("_T")[1].startswith("293")]
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    rows = rows[::every]
    first = {}
    for r in csv.DictReader(open(config.CACHE / "datasets/diff.csv")):
        if r["split"] == "test" and r["kind"] == "simulator":
            sp, th = r["specimen"], r["thick"]
            first.setdefault((sp, th), r["field"].split("_T")[0] + f"_T293_t{th}")
    out, t0 = [], time.time()
    for r in rows:
        y, kpp = render(r)
        pos, rest = r["field"].split("_T")
        th = rest.split("_t")[1]
        cands = {r["specimen"]: f"{pos}_T293_t{th}"}
        for sp in A0:
            if sp not in cands:
                cands[sp] = first[(sp, th)]
        t1 = time.perf_counter()
        fits = {sp: fit_scale(y, fid, kpp) for sp, fid in cands.items()}
        best = min(fits, key=lambda s: fits[s][1])
        srt = sorted(v[1] for v in fits.values())
        a = A0[best] * fits[best][0]
        pred = dict(specimen=best, a_A=a)
        out.append(dict(case=r["case"], field=r["field"], specimen=r["specimen"], a_A=r["a_A"], L_mm=r["L_mm"], dose=r["dose"],
                        pred_specimen=best, pred_a_A=round(a, 5), margin=round(srt[1] - srt[0], 1),
                        score=round(scoring.score_diff(pred, r), 3), sec=round(time.perf_counter() - t1, 3)))
    p = config.RESULTS / "bench" / "twin__diff_test.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    sig = json.load(open(config.RESULTS / "diff_field_signal.json"))
    summ = {}
    for name, sub in [("all", out)] + [(f"specimen={s}", [o for o in out if o["specimen"] == s]) for s in A0] + \
            [(f"L_mm={L}", [o for o in out if o["L_mm"] == L]) for L in ("600", "800", "1000", "1500", "2000")] + \
            [(f"dose={d}", [o for o in out if o["dose"] == d]) for d in ("50", "200", "1000", "noise-free")] + \
            [("weak-signal fields", [o for o in out if sig[o["field"]]["C"] <= 1000 and sig[o["field"]]["C_over_ref"] < 2.5])]:
        if not sub:
            continue
        e = np.array([o["pred_a_A"] - float(o["a_A"]) for o in sub if o["pred_specimen"] == o["specimen"]])
        sc = [o["score"] for o in sub]
        summ[name] = dict(n=len(sub), id_acc=round(float(np.mean([o["pred_specimen"] == o["specimen"] for o in sub])), 4),
                          score=round(float(np.mean(sc)), 2), score_ci95=scoring.boot_ci(sc),
                          a_bias=round(float(e.mean()), 5) if len(e) else None, a_mae=round(float(np.abs(e).mean()), 5) if len(e) else None,
                          a_p95=round(float(np.percentile(np.abs(e), 95)), 5) if len(e) else None,
                          sec_mean=round(float(np.mean([o["sec"] for o in sub])), 3))
    # blind V2 on exactly the same rows, for a paired comparison
    blind = {b["case"]: float(b["score"]) for b in csv.DictReader(open(config.RESULTS / "bench" / "v2_blind__diff_test.csv"))}
    bs = [blind[o["case"]] for o in out if o["case"] in blind]
    summ["v2_blind_on_same_rows"] = dict(n=len(bs), score=round(float(np.mean(bs)), 2), score_ci95=scoring.boot_ci(bs))
    json.dump(summ, open(config.RESULTS / "diff_twin_validation.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))
    print(f"{len(out)} patterns in {time.time() - t0:.0f}s")
