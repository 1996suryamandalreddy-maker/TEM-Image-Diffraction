"""Diffraction benchmark: render labelled patterns from dumped fields and run blind analysers (parallel, resumable)."""
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config
from .datasets import DS, FIELDS_DIFF

OUT = config.RESULTS / "bench"
_CACHE = {}


def render(row):
    from .diffraction import kpp_for, render_detector
    from .simulate import load
    f = row["field"]
    if f not in _CACHE:
        _CACHE.clear()
        _CACHE[f] = load(FIELDS_DIFF, f)
    m, a = _CACHE[f]
    kpp = kpp_for(float(row["L_mm"]), m["lam"])
    I = render_detector(a["I"], m["dk"], kpp)
    if row["dose"] == "noise-free":
        return I, kpp
    rng = np.random.default_rng(int(row["seed"]))
    return rng.poisson(I / I.mean() * float(row["dose"])).astype(float), kpp


def _one(args):
    row, method = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from . import diffraction, scoring
    y, kpp = render(row)
    t = time.perf_counter()
    if method == "v2_blind":
        r = diffraction.analyze(y, kpp)
    elif method == "v1_blind":
        import sys
        sys.path.insert(0, str(config.V1 / "solution"))
        import blind_diff
        r = blind_diff.analyze(y, kpp)
    else:
        raise ValueError(method)
    sec = time.perf_counter() - t
    truth = dict(specimen=row["specimen"], a_A=row["a_A"])
    out = {k: row[k] for k in ("case", "field", "split", "kind", "specimen", "a_A", "L_mm", "dose", "T")}
    out.update({"pred_" + k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    out["score"] = round(scoring.score_diff(dict(specimen=r["specimen"], a_A=r["a_A"] if np.isfinite(r["a_A"]) else 0), truth), 3)
    out["sec"] = round(sec, 3)
    return out


def run(method, split=None, workers=14, every=1):
    rows = list(csv.DictReader(open(DS / "diff.csv")))
    if split:
        rows = [r for r in rows if r["split"] == split]
    rows = rows[::every]
    rows.sort(key=lambda r: r["field"])
    path = OUT / f"{method}__diff{'_' + split if split else ''}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, [(r, method) for r in rows], chunksize=8))
    res.sort(key=lambda r: r["case"])
    keys = list(dict.fromkeys(k for r in res for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(res)
    print(f"{method} diff {split}: {len(res)} patterns in {time.time() - t0:.0f}s -> {path.name}")
    return res
