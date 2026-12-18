"""Diffraction benchmark (V3): render labelled patterns and run analysers, with a KEYED, atomic result cache.

A result file is reused only when its key matches: method, options, calibration content, the hash of the analysis
code (diffraction.py, diff3.py) and the dataset rows. Otherwise it is recomputed (never silently stale).
Datasets: 'v2archive' (data/datasets/diff.csv, V2's archived labels, unchanged) and 'v3' (data/v3/diff/rows.csv).
Every row carries `group` (the independent parent structure) for cluster bootstrap.
"""
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import config, provenance as pv

OUT = config.RESULTS / "v3" / "diff" / "bench"
SETS = {"v2archive": (config.CACHE / "datasets/diff.csv", config.CACHE / "fields_diff"),
        "v3": (config.CACHE / "v3/diff/rows.csv", config.CACHE / "v3/diff/fields")}
_CACHE = {}


def rows(dataset, split=None):
    path, _ = SETS[dataset]
    R = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in R:
        r["dataset"] = dataset
        if "group" not in r:
            if r.get("parent"):
                r["group"] = r["parent"]
            elif r.get("kind") == "simulator":       # TEM-view built-in specimen: one group per stage position
                r["group"] = "_".join(r["field"].split("_")[:3])
            else:
                r["group"] = r["field"]
    if split:
        R = [r for r in R if r["split"] in (split if isinstance(split, (list, tuple)) else [split])]
    return R


def render(row):
    from .diffraction import kpp_for, render_detector
    from .simulate import load
    _, fdir = SETS[row["dataset"]]
    f = row["field"]
    if f not in _CACHE:
        _CACHE.clear()
        _CACHE[f] = load(fdir, f)
    m, a = _CACHE[f]
    kpp = kpp_for(float(row["L_mm"]), m["lam"])
    I = render_detector(a["I"], m["dk"], kpp)
    if row["dose"] == "noise-free":
        return I, kpp
    rng = np.random.default_rng(int(row["seed"]))
    return rng.poisson(I / I.mean() * float(row["dose"])).astype(float), kpp


def code_hash():
    here = Path(__file__).parent
    return pv.key_of({f: pv.sha256_file(here / f) for f in ("diffraction.py", "diff3.py", "diffbench3.py")})


def _one(args):
    row, method, opts, cal = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from . import diffraction, diff3, scoring
    y, kpp = render(row)
    t = time.perf_counter()
    if method == "v2":
        r = diffraction.analyze(y, kpp, must_thr=(opts or {}).get("must_thr"))   # opts only for the veto study
    elif method == "v3":
        r = diff3.analyze(y, kpp, opts, cal)
    elif method == "v1":
        import sys
        sys.path.insert(0, str(config.V1 / "solution"))
        import blind_diff
        r = blind_diff.analyze(y, kpp)
    else:
        raise ValueError(method)
    sec = time.perf_counter() - t
    out = {k: row.get(k, "") for k in ("case", "field", "group", "split", "kind", "family", "zone", "specimen", "a_A", "L_mm", "dose", "T", "carbon_nm")}
    out.update({"pred_" + k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    a = r["a_A"] if np.isfinite(r["a_A"]) else 0.0
    out["score"] = round(scoring.score_diff(dict(specimen=r["specimen"], a_A=a), dict(specimen=row["specimen"], a_A=row["a_A"])), 4)
    out["sec"] = round(sec, 3)
    return out


def run(method, dataset, split=None, tag=None, opts=None, cal=None, workers=None, every=1, force=False):
    R = rows(dataset, split)[::every]
    key = pv.key_of(dict(method=method, opts=opts or {}, cal=cal or {}, code=code_hash(), rows=pv.key_of(R)))
    name = f"{tag or method}__{dataset}{'_' + (split if isinstance(split, str) else '+'.join(split)) if split else ''}"
    path, meta = OUT / f"{name}.csv", OUT / f"{name}.meta.json"
    if not force and path.exists() and meta.exists() and json.load(open(meta)).get("key") == key:
        return list(csv.DictReader(open(path, encoding="utf-8")))
    t0 = time.time()
    R.sort(key=lambda r: r["field"])
    with ProcessPoolExecutor(workers or config.WORKERS) as ex:
        res = list(ex.map(_one, [(r, method, opts, cal) for r in R], chunksize=8))
    res.sort(key=lambda r: r["case"])
    pv.write_csv(path, res)
    pv.write_json(meta, dict(key=key, method=method, opts=opts, cal=cal, dataset=dataset, split=split, n=len(res),
                             seconds=round(time.time() - t0, 1)))
    print(f"{name}: {len(res)} patterns in {time.time() - t0:.0f}s")
    return [{k: str(v) for k, v in r.items()} for r in res]
