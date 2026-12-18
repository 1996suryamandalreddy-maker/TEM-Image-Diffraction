"""V1 vs V2 vs V3 on identical rows wherever comparable results exist (official scorer; paired cluster bootstrap).

Sets
  CTF  test (regression)   12 V2 test fields, 240 images: V1 blind, V2 blind, V2 hybrid from the archived V2 run
                           (rescored here), V3 hybrid from results/v3/ctf (run fresh)
  CTF  fresh               8 new V3 fields, 240 images: all four methods run by V3 code (V1 via TEMCTF_V1, optional)
  CTF  imperf_fresh        112 degraded images on the fresh fields: V2 blind, V2 hybrid, V3 hybrid
  Diff test (regression)   1500 V2-archive patterns: V1 (archived), V2, V3
  Diff fresh               420 V3 fresh patterns (42 parents): V1 (optional), V2, V3
V1 numbers on V2's sets come from V2's archived benchmark CSVs (V1 code run by V2) and are rescored with the official
scorer here. Writes results/v3/comparison.json and report/v3_comparison_tables.md.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import bench, config, diffbench3 as B, provenance as pv, scoring, stats

R3 = config.RESULTS / "v3"


def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if Path(p).exists() else None


def rescore_ctf(R):
    for r in R:
        if r.get("error"):
            r["score"] = "0"
            continue
        r["score"] = str(scoring.score_ctf(r, dict(defocus_nm=r["true_df"], astigmatism_nm=r["true_A"], astigmatism_deg=r["true_ang"])))
    return R


def rescore_diff(R):
    for r in R:
        r["score"] = str(scoring.score_diff(dict(specimen=r["pred_specimen"], a_A=r["pred_a_A"] or 0), dict(specimen=r["specimen"], a_A=r["a_A"])))
    return R


def block(M, group_key, ok_key=None):
    names = list(M)
    common = set.intersection(*[{r["case"] for r in M[n]} for n in names])
    out = {"n_rows": len(common)}
    for n in names:
        R = [r for r in M[n] if r["case"] in common]
        s = np.array([float(r["score"]) for r in R])
        if not np.isfinite(s).all():
            raise ValueError(f"Non-finite score for {n}")
        d = dict(score=round(float(s.mean()), 3), ci=stats.cluster_ci(s, [r[group_key] for r in R])["ci"],
                 n_groups=len({r[group_key] for r in R}))
        if ok_key:
            ok = np.array([r["pred_specimen"] == r["specimen"] for r in R])
            d["accuracy"] = round(float(ok.mean()), 4)
        out[n] = d
    last = names[-1]
    for n in names[:-1]:
        a = {r["case"]: r for r in M[n]}
        rows = [(a[r["case"]], r) for r in M[last] if r["case"] in common]
        out[f"paired_{last}_minus_{n}"] = stats.paired_cluster([float(x["score"]) for x, _ in rows], [float(y["score"]) for _, y in rows],
                                                              [x[group_key] for x, _ in rows])
    return out


if __name__ == "__main__":
    W = config.WORKERS
    froz = json.load(open(R3 / "ctf/frozen_choice.json"))
    tag3 = froz["tag"] + "_frozen"
    res = {}
    # ---- CTF regression (archived V2 test run + V3 hybrid)
    M = {"V1 blind": rescore_ctf(load(config.RESULTS / "bench/v1_blind__test.csv")),
         "V2 blind": rescore_ctf(load(config.RESULTS / "bench/v2_blind__test.csv")),
         "V2 hybrid": rescore_ctf(load(config.RESULTS / "bench/hybrid__test.csv")),
         "V3 hybrid": load(R3 / f"ctf/bench/{tag3}__test.csv")}
    res["ctf_test_regression"] = block({k: v for k, v in M.items() if v}, "field")
    # ---- CTF fresh (all run by V3 code; V1 optional)
    M = {}
    if (R3 / "ctf/bench/v1_blind__ctf_fresh.csv").exists() and "--refit-v1" not in sys.argv:
        M["V1 blind"] = load(R3 / "ctf/bench/v1_blind__ctf_fresh.csv")
    elif (config.V1 / "solution").exists():
        M["V1 blind"] = bench.run("v1_blind", "ctf_fresh", workers=W, threads=1, out=R3 / "ctf/bench")
    M.update({"V2 blind": load(R3 / "ctf/bench/v2_blind__ctf_fresh.csv"), "V2 hybrid": load(R3 / "ctf/bench/hybrid__ctf_fresh.csv"),
              "V3 hybrid": load(R3 / f"ctf/bench/{tag3}__ctf_fresh.csv")})
    res["ctf_fresh"] = block({k: v for k, v in M.items() if v}, "field")
    M = {"V2 blind": load(R3 / "ctf/bench/v2_blind__imperf_fresh.csv"), "V2 hybrid": load(R3 / "ctf/bench/hybrid__imperf_fresh.csv"),
         "V3 hybrid": load(R3 / f"ctf/bench/{tag3}__imperf_fresh.csv")}
    res["ctf_imperf_fresh"] = block({k: v for k, v in M.items() if v}, "field")
    # ---- diffraction
    v1a = rescore_diff(load(config.RESULTS / "bench/v1_blind__diff_test.csv"))
    grp = {r["case"]: r["group"] for r in load(R3 / "diff/bench/eval_v2__v2archive_test.csv")}
    for r in v1a:
        r["group"] = grp[r["case"]]
    M = {"V1": v1a, "V2": load(R3 / "diff/bench/eval_v2__v2archive_test.csv"), "V3": load(R3 / "diff/bench/eval_v3__v2archive_test.csv")}
    res["diff_test_regression"] = block(M, "group", ok_key=True)
    M = {}
    if (R3 / "diff/bench/cmp_v1__v3_fresh.csv").exists() and "--refit-v1" not in sys.argv:
        M["V1"] = load(R3 / "diff/bench/cmp_v1__v3_fresh.csv")
    elif (config.V1 / "solution").exists():
        M["V1"] = B.run("v1", "v3", "fresh", tag="cmp_v1")
    M.update({"V2": load(R3 / "diff/bench/eval_v2__v3_fresh.csv"), "V3": load(R3 / "diff/bench/eval_v3__v3_fresh.csv")})
    res["diff_fresh"] = block(M, "group", ok_key=True)
    pv.write_json(R3 / "comparison.json", res)
    # ---- markdown
    L = ["# V1 vs V2 vs V3 on identical rows (generated by scripts/v3_50_compare.py)", "",
         "Official scorer. CI = 95 % cluster bootstrap over independent specimen groups (fields or parent structures).", ""]
    for k, d in res.items():
        L += [f"## {k} ({d['n_rows']} rows)", "", "| method | score | 95 % CI | groups | accuracy |", "|---|---|---|---|---|"]
        for n, v in d.items():
            if isinstance(v, dict) and "score" in v:
                L.append(f"| {n} | {v['score']:.3f} | {v['ci'][0]:.2f} – {v['ci'][1]:.2f} | {v['n_groups']} | {v.get('accuracy', '')} |")
        for n, v in d.items():
            if n.startswith("paired"):
                L.append(f"\n{n.replace('paired_', 'Paired ').replace('_minus_', ' − ')}: {v['mean']:+.3f} (95 % CI {v['ci'][0]:+.3f} … {v['ci'][1]:+.3f}, {v['n_groups']} groups, {v['n_rows']} rows)")
        L.append("")
    (config.V3 / "report/v3_comparison_tables.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
