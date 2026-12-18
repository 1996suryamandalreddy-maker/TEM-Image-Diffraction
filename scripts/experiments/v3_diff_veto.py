"""The V2 '110 veto' question, measured (selection sets only: V3 val + V2-archive cal).

V2 documentation says STO must show its 110 ring, but V2 code has MUST_THR = 0.0, so `wr / w_sp < 0` is never true and
the veto NEVER fires. Variants compared:
  v2_off        V2 as shipped (veto disabled)
  v2_hard_any   hard rule: a candidate whose required ring (inside the covered detector area) carries NO indexed spot weight
                is rejected (MUST_THR = 1e-9)
  v2_hard_5     ... carries < 5 % of that candidate's indexed spot weight
  v2_hard_15    ... < 15 %
  v3_soft       V3 likelihood: every ring's expected share is built in (structure factor x multiplicity^gamma x
                visibility on the detector), so a missing strong ring lowers the evidence smoothly (no hard cut)
Counts per variant: how often a veto fired on the TRUE material (false rejection), on a wrong material, and the effect.
"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import config, diffbench3 as B, provenance as pv
from v3_util_diffsum import summ

if __name__ == "__main__":
    froz = json.load(open(config.RESULTS / "v3/diff/frozen_choice.json"))
    out = {}
    V = {"v2_off": 0.0, "v2_hard_any": 1e-9, "v2_hard_5": 0.05, "v2_hard_15": 0.15}
    for ds, sp in [("v3", "val"), ("v2archive", "cal")]:
        out[f"{ds}_{sp}"] = {}
        for name, thr in V.items():
            R = B.run("v2", ds, sp, tag=f"veto_{name}", opts={"must_thr": thr})
            s = summ(R)
            fr = sum(1 for r in R if r[f"pred_veto_{r['specimen']}"])
            wrong = sum(1 for r in R for x in ("au", "si", "sto") if x != r["specimen"] and r[f"pred_veto_{x}"])
            allv = sum(1 for r in R if all(r[f"pred_veto_{x}"] for x in ("au", "si", "sto")))
            out[f"{ds}_{sp}"][name] = dict(acc=s["acc"], score=s["score"], confusion=s["confusion"], false_rejections_true_class=fr,
                                           rejections_of_wrong_class=wrong, all_vetoed=allv,
                                           false_rejections_by_class=dict(Counter(r["specimen"] for r in R if r[f"pred_veto_{r['specimen']}"])))
            print(ds, sp, name, out[f"{ds}_{sp}"][name], flush=True)
        R = B.run("v3", ds, sp, tag="sel_" + froz["variant"], opts=froz["opts"])
        s = summ(R)
        out[f"{ds}_{sp}"]["v3_soft"] = dict(acc=s["acc"], score=s["score"], confusion=s["confusion"])
        print(ds, sp, "v3_soft", out[f"{ds}_{sp}"]["v3_soft"], flush=True)
    pv.write_json(config.RESULTS / "v3/diff/veto_study.json", out)
