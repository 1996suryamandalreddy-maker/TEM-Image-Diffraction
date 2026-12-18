"""Phase 4/8: predictions for the 92 challenge cases by every method -> submissions/predictions_<method>.csv,
plus per-case uncertainty/quality reports (submissions/report_<method>.csv) and the recommended predictions.csv.

Methods (Part A = CTF, Part B = diffraction):
  ref        A: TEM-view reference fitter (from V1's run of the same kit call; runs/ref_predictions.csv)      B: -
  v1_blind   A,B: Version 1 blind (V1 submissions/predictions_blind.csv, unchanged)
  v1_twin    A,B: Version 1 twin   (V1 submissions/predictions_twin.csv, unchanged)
  v2_blind   A: V2 blind CTF (calibrated on independent gold fields)  B: V2 blind diffraction
  hybrid     A: V2 blind -> compatibility -> twin refinement (field = challenge field ch_0_0)
             B: V2 blind diffraction + batch empirical-Bayes lattice prior (temctf/diffprior.py; weights fitted on the
                32 patterns themselves, validated on independent batches in results/diff_prior_validation.json)
             (the twin diffraction model of V1 is kept as a benchmark only: on gold it is biased toward the template's
              a0 when the lattice is strained, results/diff_twin_validation.json)
  v2_twin    A: twin global search + Fisher scoring without blind input  B: V1 twin diffraction (benchmark)
Nothing here reads truth (there is none); agreement between methods is reported as agreement, not accuracy.
"""
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config

SUB = config.V2 / "submissions"
COLS = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]


def cases():
    return list(csv.DictReader(open(config.CASES_CSV)))


def _ctf(args):
    method, c = args
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from temctf import methods
    global _M
    if "_M" not in globals() or _M.name != method:
        _M = methods.get(method)
    y = np.load(config.DATA / c["file"])["image"].astype(float)
    row = dict(field="ch_0_0", dose=c["counts_per_px"])
    r = _M(y, row)
    r["case"] = c["case"]
    return r


def _diff(c):
    from temctf import diffraction
    y = np.load(config.DATA / c["file"])["pattern"].astype(float)
    r = diffraction.analyze(y, float(c["k_per_px_invA"]))
    r["case"] = c["case"]
    return r


def write(name, pred, report=None):
    SUB.mkdir(exist_ok=True)
    with open(SUB / f"predictions_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader()
        for c in cases():
            p = pred.get(c["case"], {})
            w.writerow({k: p.get(k, "") if k != "case" else c["case"] for k in COLS})
    if report:
        keys = list(dict.fromkeys(k for r in report for k in r if not isinstance(r[k], (list, dict, tuple))))
        with open(SUB / f"report_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(report)


def apply_eb(name):
    """Replace Part B a_A of predictions_<name>.csv by the batch empirical-Bayes decision; add EB columns to its report."""
    from temctf.diffprior import pool
    rep = list(csv.DictReader(open(SUB / f"report_{name}.csv")))
    D = [r for r in rep if r.get("specimen")]
    # always start from the per-pattern measurement (report_v2_blind.csv is never modified): idempotent
    meas = {r["case"]: r for r in csv.DictReader(open(SUB / "report_v2_blind.csv")) if r.get("specimen")}
    for r in D:
        r["a_A"], r["flag"] = meas[r["case"]]["a_A"], meas[r["case"]].get("flag", "")
    cases_ = [dict(specimen=r["specimen"], a_A=float(r["a_A"]), sigma_a=float(r["sigma_a"] or 0.01)) for r in D]
    eb, wts = pool(cases_)
    for r, e in zip(D, eb):
        r.update(a_blind=r["a_A"], a_A=round(e["a_eb"], 5), a_post_sd=round(e["a_post_sd"], 5), p_room=round(e["p_room"], 3),
                 p_free=round(e["p_free"], 3), eb_shrunk=e["eb_shrunk"])
        if e["eb_shrunk"] and float(r["sigma_a"] or 0) > 0.01:
            r["flag"] = (r.get("flag", "") + "; " if r.get("flag") else "") + "lattice set by batch prior (measurement weak)"
    keys = list(dict.fromkeys(k for r in rep for k in r))
    with open(SUB / f"report_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rep)
    P = list(csv.DictReader(open(SUB / f"predictions_{name}.csv")))
    m = {r["case"]: r["a_A"] for r in D}
    for p in P:
        if p["case"] in m:
            p["a_A"] = m[p["case"]]
    with open(SUB / f"predictions_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(P)
    json.dump(wts, open(SUB / f"diff_batch_prior_{name}.json", "w"), indent=1)
    print(name, "Part B: batch prior weights", {k: round(v, 3) for k, v in wts.items()},
          "| shrunk:", [r["case"] for r, e in zip(D, eb) if e["eb_shrunk"]])


def fmt(r, ctf=True):
    if ctf:
        return dict(defocus_nm=round(float(r["defocus_nm"]), 4), astigmatism_nm=round(float(r["astigmatism_nm"]), 4),
                    astigmatism_deg=round(float(r["astigmatism_deg"]) % 180, 3))
    return dict(specimen=r["specimen"], a_A=round(float(r["a_A"]), 5))


if __name__ == "__main__":
    which = sys.argv[1:] or ["v1", "v2_blind", "hybrid", "v2_twin", "eb"]
    C = cases()
    ctf = [c for c in C if c["part"] == "ctf"]
    dif = [c for c in C if c["part"] == "diffraction"]
    if "v1" in which:   # V1 files, unchanged (method B, C) + reference (A)
        for name, fn in (("v1_blind", "predictions_blind.csv"), ("v1_twin", "predictions_twin.csv")):
            shutil.copy(config.V1 / "submissions" / fn, SUB / f"predictions_{name}.csv")
        ref = {r["case"]: r for r in csv.DictReader(open(config.V1 / "runs/ref_predictions.csv"))}
        write("ref", {k: fmt(v) for k, v in ref.items()})
        print("V1 files and reference copied")
    diff_pred = diff_rep = None
    if any(m in which for m in ("v2_blind", "hybrid")):
        with ProcessPoolExecutor(14) as ex:
            diff_rep = list(ex.map(_diff, dif))
        diff_pred = {r["case"]: fmt(r, False) for r in diff_rep}
    for m in ("v2_blind", "hybrid", "v2_twin"):
        if m not in which:
            continue
        with ProcessPoolExecutor(12) as ex:
            rep = list(ex.map(_ctf, [(m, c) for c in ctf], chunksize=1))
        pred = {r["case"]: fmt(r) for r in rep}
        if m == "v2_twin":   # Part B: V1 twin diffraction model (benchmark)
            for r in csv.DictReader(open(config.V1 / "runs/twin_diff.csv")):
                pred[r["case"]] = dict(specimen=r["specimen"], a_A=float(r["a_A"]))
        else:
            pred.update(diff_pred)
        write(m, pred, rep + (diff_rep if m != "v2_twin" else []))
        print(m, "done:", len(rep), "CTF cases, mean sec %.1f" % np.mean([r["sec"] for r in rep]))
    if "eb" in which:
        apply_eb("hybrid")
    # recommended submission: hybrid (blind fallback built in) for A; V2 blind diffraction + batch prior for B
    if (SUB / "predictions_hybrid.csv").exists():
        shutil.copy(SUB / "predictions_hybrid.csv", config.V2 / "predictions.csv")
        print("predictions.csv <- predictions_hybrid.csv")
