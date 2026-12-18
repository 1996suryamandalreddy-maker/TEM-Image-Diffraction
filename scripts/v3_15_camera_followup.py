"""Experiment (separate from single-image challenge inference; does not change any default): would a follow-up
exposure of the SAME field at a shorter camera length help when the first pattern is not confident?

Protocol per field (V3 val + fresh parents; V2-archive test fields), first exposure at L in {1500, 2000} mm:
  fixed     the operator spends the whole budget at L: one pattern with dose 2D (equal total dose)
  followup  first pattern at L with dose D; if its calibrated confidence < 0.9, a second pattern of the same field at
            600 mm with dose D is acquired and the evidence of the two exposures is added (independent shot noise, same
            crystal); otherwise stop (dose D used)
  short     reference: the whole budget 2D at 600 mm from the start
D in {20, 50, 200} counts / px. Reports accuracy, official score, mean dose used, how often the follow-up was triggered
and the cases where the follow-up made the answer worse. Assumes the field does not change between exposures (no beam
damage, no drift) and that the camera length can be changed without moving the specimen.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from temctf import config, diff3, diffbench3 as B, provenance as pv
from temctf.scoring import official

OUT = config.RESULTS / "v3" / "diff"
NAMES = ["au", "si", "sto"]


def pattern(row, L, dose, seed):
    r = dict(row, L_mm=str(L), dose=str(dose), seed=str(seed))
    return B.render(r)


def decide(ev_list, T):
    s = np.sum([[e[f"logev_{sp}"] for sp in NAMES] for e in ev_list], axis=0)
    p = np.exp((s - s.max()) / T); p /= p.sum()
    return NAMES[int(np.argmax(s))], float(p.max())


def one(args):
    row, L, D, opts, cal = args
    T = cal["temperature"]
    seed0 = pv.seed_for("v3-followup", row["field"], L, D)
    out = {}
    y, kpp = pattern(row, L, 2 * D, seed0)
    r = diff3.analyze(y, kpp, opts, cal)
    out["fixed"] = (r["specimen"], r["a_A"], 2 * D)
    y, kpp = pattern(row, 600, 2 * D, seed0 + 1)
    r = diff3.analyze(y, kpp, opts, cal)
    out["short"] = (r["specimen"], r["a_A"], 2 * D)
    y, kpp = pattern(row, L, D, seed0 + 2)
    r1 = diff3.analyze(y, kpp, opts, cal)
    if r1["prob"] >= 0.9:
        out["followup"] = (r1["specimen"], r1["a_A"], D)
        trig = False
    else:
        y, kpp = pattern(row, 600, D, seed0 + 3)
        r2 = diff3.analyze(y, kpp, opts, cal)
        sp, p = decide([r1, r2], T)
        a = r2["a_A"] if r2["specimen"] == sp else (r1["a_A"] if r1["specimen"] == sp else r2[f"amap_{sp}"])
        out["followup"] = (sp, a, 2 * D)
        trig = True
    res = dict(field=row["field"], group=row["group"], specimen=row["specimen"], a_true=row["a_A"], L=L, D=D, triggered=trig)
    for k, (sp, a, dose) in out.items():
        res[k] = dict(sp=sp, correct=sp == row["specimen"], dose=dose,
                      score=official.case_score({"specimen": sp, "a_A": str(a)}, {"specimen": row["specimen"], "a_A": row["a_A"]}))
    return res


if __name__ == "__main__":
    froz = json.load(open(OUT / "frozen_choice.json"))
    cal = json.load(open(OUT / "calibration.json"))
    rows = {}
    for ds, sp in (("v3", ["val", "fresh"]), ("v2archive", "test")):
        for r in B.rows(ds, sp):
            rows.setdefault(r["field"], r)          # one row per field (geometry is re-rendered below)
    jobs = [(r, L, D, froz["opts"], cal) for r in rows.values() for L in (1500, 2000) for D in (20, 50, 200)]
    with ProcessPoolExecutor(config.WORKERS) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    summ = {}
    for key in ("all", "triggered"):
        S = res if key == "all" else [x for x in res if x["triggered"]]
        summ[key] = {m: dict(n=len(S), accuracy=round(float(np.mean([x[m]["correct"] for x in S])), 4),
                             score=round(float(np.mean([x[m]["score"] for x in S])), 3),
                             mean_dose_in_units_of_D=round(float(np.mean([x[m]["dose"] / x["D"] for x in S])), 3))
                     for m in ("fixed", "followup", "short")} if S else {}
    summ["trigger_rate"] = round(float(np.mean([x["triggered"] for x in res])), 3)
    summ["followup_worse_than_fixed"] = int(sum(x["followup"]["score"] < x["fixed"]["score"] - 1e-6 for x in res))
    summ["followup_better_than_fixed"] = int(sum(x["followup"]["score"] > x["fixed"]["score"] + 1e-6 for x in res))
    summ["by_D"] = {D: {m: round(float(np.mean([x[m]["correct"] for x in res if x["D"] == D])), 3) for m in ("fixed", "followup", "short")} for D in (20, 50, 200)}
    summ["n_fields"] = len(rows); summ["n_groups"] = len({r["group"] for r in rows.values()})
    pv.write_json(OUT / "camera_followup.json", dict(summary=summ, rows=res))
    print(json.dumps(summ, indent=1))
