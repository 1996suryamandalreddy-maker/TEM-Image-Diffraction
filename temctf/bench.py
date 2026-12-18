"""Parallel, checkpointed benchmark runner: bench.run(method, dataset) -> results/bench/<method>__<dataset>.csv

Each worker builds its own method instance (methods hold FFT caches / Node processes). Rows already in the output CSV
are skipped, so interrupted runs resume. Truth columns come from the dataset row; scores use the official case_score.
"""
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import config

OUT = config.RESULTS / "bench"
_M = None


def _init(method, opts, threads):
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    global _M
    from . import methods
    import scipy.fft
    scipy.fft.set_workers(threads)
    from . import twin
    twin.FFT_WORKERS = threads
    _M = methods.get(method, **opts)


def _one(row):
    from . import datasets, scoring
    img = datasets.render(row)
    try:
        r = _M(img, row)
        err = ""
    except Exception as e:  # keep going; record the failure
        r, err = dict(defocus_nm="", astigmatism_nm="", astigmatism_deg="", sec=""), repr(e)[:300]
    truth = dict(defocus_nm=row["defocus_nm"], astigmatism_nm=row["astigmatism_nm"], astigmatism_deg=row["astigmatism_deg"])
    sc = scoring.score_ctf(r, truth) if not err else 0.0
    out = dict(case=row["case"], field=row["field"], dose=row["dose"], group=row.get("group", ""), perturb=row.get("perturb", ""),
               level=row.get("level", ""), true_df=row["defocus_nm"], true_A=row["astigmatism_nm"], true_ang=row["astigmatism_deg"],
               score=round(sc, 3), error=err)
    out.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (list, dict, tuple))})
    return out


# modules that cannot change a CTF result (diffraction, statistics, reporting): editing them must not invalidate CTF runs
NOT_CTF = {"diff3.py", "diffbench3.py", "diffraction.py", "diffprior.py", "stats.py", "xyzgen.py", "pipeline.py"}


def cache_key(method, opts, rows):
    """V3: rows are reused only under the same method, options, analysis code, calibrations and dataset rows."""
    from . import provenance as pv
    here = Path(__file__).parent
    code = {f.name: pv.sha256_file(f) for f in sorted(here.glob("*.py")) if f.name not in NOT_CTF}
    cal = {f.name: pv.sha256_file(f) for f in sorted((config.RESULTS / "calibration").glob("*.json"))}
    return pv.key_of(dict(method=method, opts=opts or {}, code=code, cal=cal, rows=pv.key_of(rows)))


def run(method, dataset, workers=8, threads=2, opts=None, tag=None, limit=None, every=1, out=None):
    from . import datasets, provenance as pv
    out = Path(out) if out else OUT
    out.mkdir(parents=True, exist_ok=True)
    name = f"{tag or method}__{dataset}"
    path = out / f"{name}.csv"
    rows = datasets.read(dataset)[::every][:limit]
    key = cache_key(method, opts, rows)
    meta = out / f"{name}.meta.json"
    done = {}
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key:
        done = {r["case"]: r for r in csv.DictReader(open(path))}   # resume an interrupted run of the SAME configuration
    elif path.exists():
        print(f"{name}: existing results were made with a different configuration -> recomputed")
    pv.write_json(meta, dict(key=key, method=method, opts=opts or {}, dataset=dataset, complete=False))
    todo = [r for r in rows if r["case"] not in done]
    results = list(done.values())
    t0 = time.time()
    if todo:
        if workers <= 1:
            _init(method, opts or {}, threads)
            it = (_one(r) for r in todo)
            for i, r in enumerate(it):
                results.append(r); _save(path, results)
        else:
            with ProcessPoolExecutor(workers, initializer=_init, initargs=(method, opts or {}, threads)) as ex:
                futs = [ex.submit(_one, r) for r in todo]
                for i, f in enumerate(as_completed(futs)):
                    results.append(f.result())
                    if i % 10 == 0 or i == len(futs) - 1:
                        _save(path, results)
    order = {r["case"]: i for i, r in enumerate(rows)}
    results = sorted([r for r in results if r["case"] in order], key=lambda r: order[r["case"]])
    _save(path, results)
    pv.write_json(meta, dict(key=key, method=method, opts=opts or {}, dataset=dataset, complete=True, n=len(results),
                             seconds=round(time.time() - t0, 1), workers=workers, threads=threads))
    print(f"{name}: {len(results)} rows ({len(todo)} new) in {time.time() - t0:.0f}s")
    return results


def _save(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def load(method, dataset):
    p = OUT / f"{method}__{dataset}.csv"
    return list(csv.DictReader(open(p))) if p.exists() else []


def summary(rows, by="group"):
    from .scoring import ctf_metrics
    ok = [r for r in rows if not r.get("error")]
    out = {"all": ctf_metrics(ok)} if ok else {}
    groups = sorted({r[by] for r in ok}, key=lambda g: (len(g), g))
    for g in groups:
        out[g] = ctf_metrics([r for r in ok if r[by] == g])
    out["n_errors"] = len(rows) - len(ok)
    return out
