"""Local predictions for the 92 challenge cases (V3). One recommended command, always computed fresh:

    python scripts/s10_challenge_predict.py                     # frozen CTF choice (results/v3/ctf) + V3 diffraction (+ batch prior if
                                                                # results/v3/diff/frozen_choice.json enables it)
    python scripts/s10_challenge_predict.py --ctf v2_blind      # blind-only CTF (no simulator field needed)
    python scripts/s10_challenge_predict.py --diff v2 --pool off --out <folder>

Nothing is read from earlier runs: CTF and diffraction are re-analysed from the case files every time, the batch prior is
applied in memory to this run's own measurements (so applying it is idempotent by construction), and files are written
only after the complete result passes validate(). A failed or partial run exits non-zero and leaves the previous files
untouched, so a stale file can never be promoted.

Outputs in --out (default local_predictions/; local technical files, not a submission):
  predictions_<ctf>_<diff>[_pooled].csv     the six official columns, 92 rows
  predictions_<ctf>_<diff>_unpooled.csv     the same without the batch prior (always written)
  report_<tag>.csv                           per case: estimates, raw / bias-corrected / pooled lattice, sigmas, routing,
                                             flags, confidence
  run_<tag>.json                             options, code + input hashes, environment, timing, routing counts
and, only for the default (recommended) configuration, predictions.csv in the V3 root.
Optional comparison files (V1, reference) are NOT produced here: see scripts/v3_compare_challenge.py.
Never reads truth (there is none for the challenge); agreement between methods is agreement, not accuracy.
"""
import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, provenance as pv

COLS = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]
ALLOWED = set(config.SPECIMENS)
N_CTF, N_DIFF = 60, 32


class ValidationError(RuntimeError):
    pass


def cases():
    config.require(config.CASES_CSV, "challenge cases.csv")
    return list(csv.DictReader(open(config.CASES_CSV, encoding="utf-8")))


# ------------------------------------------------------------------ workers
_M = None


def _ctf(args):
    method, opts, c = args
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from temctf import methods
    global _M
    if _M is None or _M.name != method:
        _M = methods.get(method, **opts)
    y = np.load(config.DATA / c["file"])["image"].astype(float)
    r = _M(y, dict(field="ch_0_0", dose=c["counts_per_px"], case=c["case"]))
    r["case"] = c["case"]
    from temctf.post import reliability
    return reliability.apply(r)          # V3 flag from the recorded diagnostics (never changes an estimate)


def _diff(args):
    method, c, cal = args
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    y = np.load(config.DATA / c["file"])["pattern"].astype(float)
    kpp = float(c["k_per_px_invA"])
    if method == "v3":
        from temctf import diff3
        r = diff3.analyze(y, kpp, cal.get("opts"), cal)
    else:
        from temctf import diffraction
        r = diffraction.analyze(y, kpp)
    r["case"] = c["case"]
    return r


# ------------------------------------------------------------------ validation
def wrap_angle(a, nd=3):
    """Round, then wrap into [0, 180): 179.9996 rounds to 180.000 and becomes 0.0."""
    v = round(float(a) % 180.0, nd)
    return 0.0 if v >= 180.0 else v


def validate(pred_rows, cs):
    """Schema, IDs, classes, units, finiteness, blanks, angle range. Raises ValidationError with every problem found."""
    errs = []
    ctf_ids = {c["case"] for c in cs if c["part"] == "ctf"}
    dif_ids = {c["case"] for c in cs if c["part"] == "diffraction"}
    if len(ctf_ids) != N_CTF or len(dif_ids) != N_DIFF:
        errs.append(f"cases.csv has {len(ctf_ids)} CTF and {len(dif_ids)} diffraction cases (expected {N_CTF}/{N_DIFF})")
    ids = [r["case"] for r in pred_rows]
    if len(ids) != len(set(ids)):
        errs.append("duplicate case ids")
    if set(ids) != ctf_ids | dif_ids:
        errs.append(f"ids differ from cases.csv: missing {sorted((ctf_ids | dif_ids) - set(ids))[:5]}, extra {sorted(set(ids) - (ctf_ids | dif_ids))[:5]}")
    for r in pred_rows:
        if list(r) != COLS:
            errs.append(f"{r.get('case')}: columns {list(r)}"); continue
        def num(k):
            try:
                v = float(r[k])
            except (TypeError, ValueError):
                errs.append(f"{r['case']}: {k}={r[k]!r} not a number"); return None
            if not math.isfinite(v):
                errs.append(f"{r['case']}: {k} not finite")
                return None
            return v
        if r["case"] in ctf_ids:
            df, A, ang = num("defocus_nm"), num("astigmatism_nm"), num("astigmatism_deg")
            if df is not None and not -1000 < df < 1000:
                errs.append(f"{r['case']}: defocus {df} nm outside +-1000 nm (units?)")
            if A is not None and not 0 <= A < 300:
                errs.append(f"{r['case']}: astigmatism {A} nm outside [0, 300)")
            if ang is not None and not 0 <= ang < 180:
                errs.append(f"{r['case']}: angle {ang} outside [0, 180)")
            if r["specimen"] != "" or r["a_A"] != "":
                errs.append(f"{r['case']}: CTF row must leave specimen/a_A blank")
        elif r["case"] in dif_ids:
            if r["specimen"] not in ALLOWED:
                errs.append(f"{r['case']}: specimen {r['specimen']!r} not in {sorted(ALLOWED)}")
            a = num("a_A")
            if a is not None and not 3.0 < a < 7.0:
                errs.append(f"{r['case']}: a = {a} Å outside (3, 7) (units?)")
            if any(r[k] != "" for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")):
                errs.append(f"{r['case']}: diffraction row must leave CTF columns blank")
    if errs:
        raise ValidationError("predictions failed validation:\n  " + "\n  ".join(errs[:40]))
    return True


def table(cs, ctf, dif, a_key="a_A"):
    out = []
    for c in cs:
        r = dict.fromkeys(COLS, ""); r["case"] = c["case"]
        if c["part"] == "ctf":
            p = ctf[c["case"]]
            r.update(defocus_nm=round(float(p["defocus_nm"]), 4), astigmatism_nm=round(abs(float(p["astigmatism_nm"])), 4),
                     astigmatism_deg=wrap_angle(p["astigmatism_deg"]))
        else:
            p = dif[c["case"]]
            r.update(specimen=p["specimen"], a_A=round(float(p[a_key]), 5))
        out.append({k: ("" if r[k] == "" else str(r[k])) for k in COLS})
    return out


def frozen_diff_choice():
    p = config.RESULTS / "v3" / "diff" / "frozen_choice.json"
    return json.load(open(p)) if p.exists() else {}


def diff_calibration():
    p = config.RESULTS / "v3" / "diff" / "calibration.json"
    return json.load(open(p)) if p.exists() else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctf", default="auto", choices=["auto", "hybrid_v3", "hybrid", "v2_blind", "v2_twin"],
                    help="auto = frozen CTF choice (results/v3/ctf/frozen_choice.json), else the V2 hybrid")
    ap.add_argument("--diff", default=None, choices=["v3", "v2"], help="default: frozen choice (results/v3/diff/frozen_choice.json), else v3")
    ap.add_argument("--pool", default="auto", choices=["auto", "on", "off"], help="batch prior; auto = frozen choice")
    ap.add_argument("--out", default=str(config.SUB))
    ap.add_argument("--workers", type=int, default=config.WORKERS)
    a = ap.parse_args(argv)
    t0 = time.time()
    froz = frozen_diff_choice()
    fc = config.RESULTS / "v3/ctf/frozen_choice.json"
    cfroz = json.load(open(fc)) if fc.exists() else {"method": "hybrid", "opts": {}}
    ctf_method = cfroz["method"] if a.ctf == "auto" else a.ctf
    ctf_opts = cfroz.get("opts", {}) if ctf_method == cfroz["method"] else {}
    dmethod = a.diff or froz.get("method", "v3")
    pool = (froz.get("pool", False) if a.pool == "auto" else a.pool == "on")
    if pool == "adaptive":       # pool only if this batch's own EM room-temperature weight is high (no truth used)
        pool = "adaptive"
    cal = diff_calibration() if dmethod == "v3" else {}
    if dmethod == "v3" and froz.get("opts"):
        cal = dict(cal, opts=froz["opts"])
    cs = cases()
    for c in cs:
        config.require(config.DATA / c["file"], f"case file {c['file']}")
    if ctf_method != "v2_blind":
        config.require(config.CACHE / "fields_tem" / "ch_0_0.bin", "challenge-field dump (data/fields_tem/ch_0_0.bin)")
    ctf_c = [c for c in cs if c["part"] == "ctf"]
    dif_c = [c for c in cs if c["part"] == "diffraction"]
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        drep = list(ex.map(_diff, [(dmethod, c, cal) for c in dif_c]))
        crep = list(ex.map(_ctf, [(ctf_method, ctf_opts, c) for c in ctf_c], chunksize=1))
    dif = {r["case"]: r for r in drep}
    ctf = {r["case"]: r for r in crep}
    # lattice columns: raw (uncorrected), bias-corrected (a_A of the analyser), pooled (optional)
    for r in drep:
        r["a_biascorr"] = r["a_A"]
        r["a_unpooled"] = r["a_A"]
    if pool:
        from temctf.diffprior import pool as eb_pool
        eb, wts = eb_pool([dict(specimen=r["specimen"], a_A=float(r["a_biascorr"]),
                                sigma_a=float(r["sigma_a"]) if np.isfinite(r["sigma_a"]) else 0.01) for r in drep])
        if pool == "adaptive" and wts["room"] < froz.get("pool_w_room_min", 0.7):
            eb = [dict(e, a_eb=r["a_biascorr"], eb_shrunk=False) for e, r in zip(eb, drep)]   # rule says: do not pool
        for r, e in zip(drep, eb):
            r.update(a_pooled=e["a_eb"], a_post_sd=e["a_post_sd"], p_room=e["p_room"], p_free=e["p_free"],
                     pool_shift=e["a_eb"] - r["a_biascorr"], prior_dominated=bool(e["eb_shrunk"]))
            if e["eb_shrunk"]:
                r["flag"] = (r["flag"] + "; " if r.get("flag") else "") + "lattice set mainly by the batch prior"
    else:
        wts = None
    tag = f"{ctf_method}_{dmethod}"
    unpooled = table(cs, ctf, dif, "a_unpooled")
    final = table(cs, ctf, dif, "a_pooled" if pool else "a_unpooled")
    validate(unpooled, cs)
    validate(final, cs)
    # pooling may change only lattice values
    for u, f in zip(unpooled, final):
        assert {k: v for k, v in u.items() if k != "a_A"} == {k: v for k, v in f.items() if k != "a_A"}
    out = Path(a.out)
    rec = dict(ctf=ctf_method, ctf_opts=ctf_opts, diff=dmethod, pool=pool, pool_weights=wts, frozen_choice=froz, workers=a.workers,
               seconds=round(time.time() - t0, 1),
               routing=dict(__import__("collections").Counter(r.get("selected", ctf_method) for r in crep)),
               code=pv.digest(pv.sha256_tree(config.V3 / "temctf", "**/*.py")),
               inputs=dict(cases=pv.sha256_file(config.CASES_CSV), challenge=pv.digest(pv.sha256_tree(config.DATA)),
                           ch_0_0=pv.sha256_file(config.CACHE / "fields_tem/ch_0_0.bin") if (config.CACHE / "fields_tem/ch_0_0.bin").exists() else None),
               calibrations={p.name: pv.sha256_file(p) for p in sorted((config.RESULTS / "calibration").glob("*.json"))}
               | ({"v3_diff_calibration.json": pv.sha256_file(config.RESULTS / "v3/diff/calibration.json")} if (config.RESULTS / "v3/diff/calibration.json").exists() else {}),
               environment=pv.environment())
    report = []
    for c in cs:
        r = (ctf if c["part"] == "ctf" else dif)[c["case"]]
        report.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (list, dict, tuple))})
    name = tag + ("_pooled" if pool else "")
    pv.write_csv(out / f"predictions_{tag}_unpooled.csv", unpooled, COLS)
    pv.write_csv(out / f"predictions_{name}.csv", final, COLS)
    pv.write_csv(out / f"report_{name}.csv", report)
    rec["outputs"] = {p: pv.sha256_file(out / p) for p in (f"predictions_{tag}_unpooled.csv", f"predictions_{name}.csv")}
    recommended = a.ctf == "auto" and a.diff is None and a.pool == "auto" and Path(a.out) == Path(config.SUB)
    if recommended:
        pv.write_csv(config.V3 / "predictions.csv", final, COLS)
        rec["outputs"]["predictions.csv"] = pv.sha256_file(config.V3 / "predictions.csv")
    pv.write_json(out / f"run_{name}.json", rec)
    print(f"{name}: {len(crep)} CTF + {len(drep)} diffraction cases validated in {rec['seconds']} s; routing {rec['routing']}"
          + ("; predictions.csv updated" if recommended else ""))
    return rec


if __name__ == "__main__":
    try:
        main()
    except ValidationError as e:
        print(e, file=sys.stderr)
        sys.exit(2)
