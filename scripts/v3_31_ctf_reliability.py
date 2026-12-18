"""CTF reliability flag: selection on development data, then evaluation on the fresh sets (no refitting of anything).

Background: the fresh degraded-image evaluation (scripts/v3_30_ctf_evaluate.py) showed that the first V3 flag
(blind route reliable when ring-order margin >= 0.02) called 7 drifted images "reliable" that scored 0. Because that
problem was SEEN on the fresh set, the replacement rule is chosen only on development data and the fresh results are
reported as "after a look at the fresh set" (they no longer count as fully blind for this one flag).

    python scripts/v3_31_ctf_reliability.py select     # grid on development blind fits -> reliability_selection.json
    python scripts/v3_31_ctf_reliability.py evaluate   # old vs new flag on fresh / degraded-fresh / test results

Development data (all blind fits, every one with known truth, none from a fresh field): V2 stress sets dose, defocus,
astig, specimen, imperf (results/bench) and V3 imperf_val (results/v3/ctf/bench).
Rule family: reliable = (ring-order margin >= M) and (blind sigma_df <= S). Objective: fewest reliable fits with
score < 50, subject to <= 3 % of good fits (score >= 90) flagged unreliable; ties -> fewer reliable fits < 90.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, provenance as pv
from temctf.post import reliability

OUT = config.RESULTS / "v3" / "ctf"
DEV = [config.RESULTS / f"bench/v2_blind__{k}.csv" for k in ("dose", "defocus", "astig", "specimen", "imperf")] + \
      [OUT / "bench/v2_blind__imperf_val.csv"]


def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def select():
    pool = [r for p in DEV for r in load(p)]
    s = np.array([float(r["score"]) for r in pool])
    m = np.array([float(r["margin"]) for r in pool])
    sd = np.array([float(r["sigma_df"]) for r in pool])
    bad, good = s < 90, s >= 90
    grid = []
    for M in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2):
        for S in (0.2, 0.22, 0.25, 0.28, 0.3, 0.35, np.inf):
            rel = (m >= M) & (sd <= S)
            grid.append(dict(margin_min=M, sigma_df_max_nm=S if np.isfinite(S) else None, reliable=int(rel.sum()),
                             reliable_lt50=int((rel & (s < 50)).sum()), reliable_lt90=int((rel & bad).sum()),
                             good_flagged=int((~rel & good).sum()), good_flagged_frac=round(float((~rel & good).sum() / good.sum()), 4)))
    ok = [g for g in grid if g["good_flagged_frac"] <= 0.03]
    best = min(ok, key=lambda g: (g["reliable_lt50"], g["reliable_lt90"], g["good_flagged"]))
    old = next(g for g in grid if g["margin_min"] == 0.02 and g["sigma_df_max_nm"] is None)
    res = dict(dev_files=[str(p.relative_to(config.V3)) for p in DEV], n=len(pool), n_good=int(good.sum()), n_bad=int(bad.sum()),
               old_rule=old, chosen=best, grid=grid,
               module_constants=dict(MARGIN_MIN=reliability.MARGIN_MIN, SIGMA_DF_MAX_NM=reliability.SIGMA_DF_MAX_NM))
    assert (best["margin_min"], best["sigma_df_max_nm"]) == (reliability.MARGIN_MIN, reliability.SIGMA_DF_MAX_NM), \
        f"temctf/post/reliability.py constants differ from the selection {best}"
    pv.write_json(OUT / "reliability_selection.json", res)
    print("old", old)
    print("chosen", best)


def score(R, flag):
    s = np.array([float(r["score"]) for r in R])
    rel = np.array([flag(r) for r in R])
    return dict(n=len(R), reliable=int(rel.sum()), mean_score_reliable=round(float(s[rel].mean()), 2) if rel.any() else None,
                mean_score_unreliable=round(float(s[~rel].mean()), 2) if (~rel).any() else None,
                reliable_lt50=int((rel & (s < 50)).sum()), reliable_lt90=int((rel & (s < 90)).sum()),
                failures_lt50=int((s < 50).sum()), failures_flagged=int((~rel & (s < 50)).sum()),
                good_flagged=int((~rel & (s >= 90)).sum()), n_good=int((s >= 90).sum()))


def old_flag(r):
    if (r.get("selected") or "blind") == "twin":
        return True
    m = r.get("blind_margin", r.get("margin"))
    return float(m) >= 0.02


def evaluate():
    froz = json.load(open(OUT / "frozen_choice.json"))
    t3 = froz["tag"] + "_frozen"
    res = {}
    for ds in ("ctf_fresh", "imperf_fresh", "test"):
        for tag, label in ((t3, "V3 hybrid"), ("v2_blind", "blind only (experimental-data route)")):
            p = OUT / f"bench/{tag}__{ds}.csv"
            if not p.exists():
                continue
            R = load(p)
            new = lambda r: reliability.ctf_reliable(r)[0]
            d = dict(old=score(R, old_flag), new=score(R, new))
            if ds == "imperf_fresh":
                d["by_group_new"] = {}
                for g in sorted({r["group"] for r in R}):
                    G = [r for r in R if r["group"] == g]
                    d["by_group_new"][g] = dict(n=len(G), reliable=int(sum(new(r) for r in G)),
                                                mean_score=round(float(np.mean([float(r["score"]) for r in G])), 1))
            res[f"{ds} / {label}"] = d
    pv.write_json(OUT / "reliability_evaluation.json", dict(note="rule chosen on development data after the fresh-set "
                  "problem was seen; fresh numbers are therefore not fully blind for this flag", results=res))
    for k, v in res.items():
        print(k, "\n  old", v["old"], "\n  new", v["new"])


if __name__ == "__main__":
    {"select": select, "evaluate": evaluate}[sys.argv[1]]()
