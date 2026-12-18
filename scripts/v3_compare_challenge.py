"""OPTIONAL: agreement between V1, V2 and V3 predictions on the 92 challenge cases (read-only use of V1 / V2 files).

There is no truth for the challenge cases on this machine: this table shows where versions AGREE or DISAGREE, and the
official metric is used only as a 'distance' between two prediction files. Agreement is not accuracy.
    python scripts/v3_compare_challenge.py [--v1 PATH] [--v2 PATH] [--v3 PATH]
Default paths: V1 = $TEMCTF_V1/predictions.csv, V2 = archive/v2/predictions.csv, V3 = predictions.csv.
Writes results/v3/challenge_agreement.json and .csv (changed rows with the V3 reason).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import config, provenance as pv, scoring


def load(p):
    return {r["case"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=str(config.V1 / "predictions.csv"))
    ap.add_argument("--v2", default=str(config.V3 / "archive/v2" / "predictions.csv"))
    ap.add_argument("--v3", default=str(config.V3 / "predictions.csv"))
    a = ap.parse_args()
    P = {k: load(p) for k, p in (("V1", a.v1), ("V2", a.v2), ("V3", a.v3)) if Path(p).exists()}
    rep = {}
    for rp in sorted(config.SUB.glob("report_*.csv")):
        if "unpooled" not in rp.name:
            rep = load(rp)
    out, rows = {"files": {k: (Path(p).relative_to(config.V3).as_posix() if Path(p).is_relative_to(config.V3) else Path(p).name) for k, p in (("V1", a.v1), ("V2", a.v2), ("V3", a.v3)) if Path(p).exists()}}, []
    for x, y in (("V2", "V3"), ("V1", "V3"), ("V1", "V2")):
        if x not in P or y not in P:
            continue
        ctf = [scoring.score_ctf(P[x][c], P[y][c]) for c in P[y] if c.startswith("ctf")]
        dif = [c for c in P[y] if c.startswith("diff")]
        same_sp = sum(P[x][c]["specimen"] == P[y][c]["specimen"] for c in dif)
        da = [abs(float(P[x][c]["a_A"]) - float(P[y][c]["a_A"])) for c in dif if P[x][c]["specimen"] == P[y][c]["specimen"]]
        out[f"{x}_vs_{y}"] = dict(ctf_mean_agreement_score=round(sum(ctf) / len(ctf), 3), ctf_cases_lt90=sum(s < 90 for s in ctf),
                                  diff_same_specimen=f"{same_sp}/{len(dif)}", diff_max_abs_da_A=round(max(da), 4) if da else None)
    if "V2" in P and "V3" in P:
        for c in sorted(P["V3"]):
            v2, v3 = P["V2"][c], P["V3"][c]
            if c.startswith("diff") and (v2["specimen"] != v3["specimen"] or abs(float(v2["a_A"]) - float(v3["a_A"])) > 0.005):
                rows.append(dict(case=c, v2_specimen=v2["specimen"], v3_specimen=v3["specimen"], v2_a=v2["a_A"], v3_a=v3["a_A"],
                                 v3_prob=rep.get(c, {}).get("prob", ""), v3_quality=rep.get(c, {}).get("quality", ""),
                                 v3_flag=rep.get(c, {}).get("flag", "")))
            if c.startswith("ctf") and scoring.score_ctf(v2, v3) < 95:
                rows.append(dict(case=c, v2=(v2["defocus_nm"], v2["astigmatism_nm"], v2["astigmatism_deg"]),
                                 v3=(v3["defocus_nm"], v3["astigmatism_nm"], v3["astigmatism_deg"]),
                                 v3_route=rep.get(c, {}).get("selected", ""), v3_reason=rep.get(c, {}).get("reason", "")))
    out["changed_rows_v2_to_v3"] = rows
    pv.write_json(config.RESULTS / "v3/challenge_agreement.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "changed_rows_v2_to_v3"}, indent=1))
    print(len(rows), "rows changed V2 -> V3 (see results/v3/challenge_agreement.json)")
