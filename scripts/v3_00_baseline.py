"""V3 phase 0: freeze the V2 baseline (read-only) and rescore its STORED results with the official metric.

Writes (V3 only; V2 is never written):
  results/v3/baseline/manifest.json   code / input / calibration / prediction hashes of V2, environment, seeds
  results/v3/baseline/rescore.json    official-metric rescoring of stored V2 benchmark rows (no refitting), checks of
                                      documented numbers, routing counts, field counts, diffraction confusion matrix
This is RESCORING of stored predictions, not regeneration: no image is re-rendered and no fit is re-run here.
    python scripts/v3_00_baseline.py [V2_ROOT]
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
from temctf import config, provenance as pv
from temctf.scoring import official

V2 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "archive/v2"
OUT = config.RESULTS / "v3" / "baseline"


def rows(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def rescore_ctf(R):
    out = []
    for r in R:
        if r.get("error"):
            out.append(0.0); continue
        p = {k: r[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")}
        t = dict(defocus_nm=r["true_df"], astigmatism_nm=r["true_A"], astigmatism_deg=r["true_ang"])
        out.append(official.case_score(p, t))
    return np.array(out)


def rescore_diff(R):
    return np.array([official.case_score({"specimen": r["pred_specimen"], "a_A": r["pred_a_A"]},
                                         {"specimen": r["specimen"], "a_A": r["a_A"]}) for r in R])


def optional_hash(p):
    return pv.sha256_file(p) if p.is_file() else None


def main():
    man = dict(v2_root=V2.name, seeds=dict(SEED=config.SEED, note="V2 seeds: SEED+1 (CTF datasets), +7 (xyzg), +11/+12 (diffraction)"))
    man["code"] = {d: pv.digest(pv.sha256_tree(V2 / d, "**/*.py")) for d in ("temctf", "scripts", "tests", "dashboard")}
    man["code_files"] = {d: pv.sha256_tree(V2 / d, "**/*.py") for d in ("temctf", "scripts", "tests", "dashboard")}
    man["launchers"] = {p.name: pv.sha256_file(p) for p in V2.glob("*.ps1")}
    man["inputs"] = {
        "kit_challenge": pv.digest(pv.sha256_tree(config.CHALLENGE)),
        "kit_challenge_files": len(pv.sha256_tree(config.CHALLENGE)),
        "temview_js": pv.digest(pv.sha256_tree(config.TEMVIEW / "js")),
        "datasets": pv.sha256_tree(V2 / "data/datasets"),
        "fields_tem_manifest": optional_hash(V2 / "data/fields_tem/manifest.json"),
        "fields_diff_manifest": optional_hash(V2 / "data/fields_diff/manifest.json"),
        "xyz": pv.digest(pv.sha256_tree(V2 / "data/xyz")),
        "ch_0_0": optional_hash(V2 / "data/fields_tem/ch_0_0.bin"),
    }
    man["calibrations"] = {p.name: dict(sha256=pv.sha256_file(p), content=json.load(open(p)))
                           for p in sorted((V2 / "results/calibration").glob("*.json"))}
    man["predictions"] = {p.name: pv.sha256_file(p) for p in sorted((V2 / "submissions").glob("*.csv"))}
    man["predictions"]["predictions.csv"] = pv.sha256_file(V2 / "predictions.csv")
    man["routing_challenge"] = Counter(r.get("selected", "") for r in rows(V2 / "submissions/report_hybrid.csv") if r["case"].startswith("ctf"))
    man["environment"] = pv.environment()
    pv.write_json(OUT / "manifest.json", man)

    B = V2 / "results/bench"
    res = {"note": "rescoring of stored V2 rows with the official case_score; no data regenerated"}
    ctf = {}
    for p in sorted(B.glob("*.csv")):
        if "diff" in p.name or p.name.startswith("abl_"):
            continue
        R = rows(p)
        if not R or "true_df" not in R[0]:
            continue
        s = rescore_ctf(R)
        stored = np.array([float(r["score"]) for r in R])
        ctf[p.stem] = dict(n=len(R), rescored=round(float(s.mean()), 3), stored=round(float(stored.mean()), 3),
                           max_abs_diff=round(float(np.abs(s - stored).max()), 4), n_fields=len({r["field"] for r in R}),
                           n_errors=sum(bool(r.get("error")) for r in R))
        if "selected" in R[0]:
            ctf[p.stem]["routing"] = dict(Counter(r["selected"] for r in R))
    res["ctf"] = ctf
    # documented-claim checks
    t = rows(B / "v2_blind__test.csv"); h = rows(B / "hybrid__test.csv")
    res["claims"] = {
        "v2_blind_test_mean (doc 99.10, review 99.101)": round(float(rescore_ctf(t).mean()), 3),
        "hybrid_test_mean (doc 99.99, review 99.986)": round(float(rescore_ctf(h).mean()), 3),
        "ctf_test_fields (README said 20 per split; actual)": sorted({r["field"] for r in t}),
        "ctf_test_n_fields": len({r["field"] for r in t}),
        "imperf_hybrid_routing (README said all fell back)": dict(Counter(r["selected"] for r in rows(B / "hybrid__imperf.csv"))),
    }
    D = rows(B / "v2_blind__diff_test.csv")
    s = rescore_diff(D)
    conf = defaultdict(Counter)
    for r in D:
        conf[r["specimen"]][r["pred_specimen"]] += 1
    sig = json.load(open(V2 / "results/diff_field_signal.json"))
    strong = [(sig[r["field"]]["C"] > 1000 or sig[r["field"]]["C_over_ref"] >= 2.5) for r in D]
    weak_by_sp = Counter(r["specimen"] for r, st in zip(D, strong) if not st)
    prob = np.array([float(r["pred_prob"]) for r in D]); ok = np.array([r["pred_specimen"] == r["specimen"] for r in D])
    res["diffraction_test"] = dict(n=len(D), correct=int(ok.sum()), score=round(float(s.mean()), 3),
                                  confusion={k: dict(v) for k, v in conf.items()},
                                  n_strong=int(sum(strong)), weak_by_specimen=dict(weak_by_sp),
                                  strong_score=round(float(s[np.array(strong)].mean()), 3),
                                  conf_ge_090=dict(n=int((prob >= 0.9).sum()), correct=int(ok[prob >= 0.9].sum())),
                                  fields=len({r["field"] for r in D}))
    # interval coverage of the stored V2 lattice sigma (correct identifications with finite sigma)
    e = np.array([float(r["pred_a_A"]) - float(r["a_A"]) for r in D]); sg = np.array([float(r["pred_sigma_a"] or "nan") for r in D])
    v = ok & np.isfinite(sg) & (sg > 0)
    res["diffraction_test"]["cov95_correct_valid"] = dict(denominator=int(v.sum()), missing_sigma=int((ok & ~(np.isfinite(sg) & (sg > 0))).sum()),
                                                          coverage=round(float((np.abs(e[v]) < 1.96 * sg[v]).mean()), 3))
    pv.write_json(OUT / "rescore.json", res)
    print(json.dumps(res["claims"], indent=1)); print(json.dumps(res["diffraction_test"], indent=1))


if __name__ == "__main__":
    main()
