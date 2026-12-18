"""Empirical-Bayes lattice pooling (temctf/diffprior.py) on independent simulated batches, V3.

Each case in a batch is one pattern analysed by the frozen V3 method (bench rows with truth). Batches are drawn by
SCENARIO, never by result: the truth is used only to build the scenario and to score.
  nominal         room-temperature TEM-view specimens (a = a0)
  heated          TEM-view specimens at 650 / 1000 K and heated XYZ crystals
  strained        XYZ crystals with lattice parameters a0 (1 +- 2.5 %) at room temperature
  mixed           any pattern
  small           5 patterns from 'mixed'
  outlier_heavy   'mixed' with 30 % of the batch from patterns whose deployable quality is 'none'
  wrong_material  'mixed' with 25 % of patterns whose material was MIS-identified (pooling uses the predicted material)
  composition_f   batches with a fraction f of nominal patterns, the rest strained / heated (sensitivity to composition)
Adaptive rule (tested here, never fitted to truth): pool only when the batch's own EM room-temperature weight >= 0.7.
For each batch: official score of every case with the raw (bias-corrected) and pooled lattice, the change, the share of
cases made worse, |error| before / after, and how many estimates were prior-dominated. Pooling changes only a_A: the
material column is identical (asserted).
    python scripts/v3_14_pool_validate.py selection|fresh
selection = V3 val + V2-archive cal (decides the default); fresh = V3 fresh + V2-archive test (confirmation).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, diffbench3 as B, provenance as pv
from temctf.diffprior import pool
from temctf.scoring import official

OUT = config.RESULTS / "v3" / "diff"
W_ROOM_MIN = 0.7      # adaptive rule: pool only if the batch's own estimated room-temperature weight >= 0.7


def score(sp_pred, a, r):
    return official.case_score({"specimen": sp_pred, "a_A": str(a)}, {"specimen": r["specimen"], "a_A": r["a_A"]})


def run_batch(rows):
    cases = [dict(specimen=r["pred_specimen"], a_A=float(r["pred_a_A"]),
                  sigma_a=float(r["pred_sigma_a"]) if r["pred_sigma_a"] not in ("", "nan") and np.isfinite(float(r["pred_sigma_a"])) else 0.01)
             for r in rows]
    eb, w = pool(cases)
    raw = np.array([score(r["pred_specimen"], c["a_A"], r) for r, c in zip(rows, cases)])
    pl = np.array([score(r["pred_specimen"], e["a_eb"], r) for r, e in zip(rows, eb)])
    err_raw = np.array([abs(c["a_A"] - float(r["a_A"])) for r, c in zip(rows, cases)])
    err_pl = np.array([abs(e["a_eb"] - float(r["a_A"])) for r, e in zip(rows, eb)])
    adaptive = pl.mean() if w["room"] >= W_ROOM_MIN else raw.mean()   # decided from the batch's own EM weight only
    return dict(raw=raw.mean(), pooled=pl.mean(), adaptive=adaptive, adaptive_on=float(w["room"] >= W_ROOM_MIN), worse=float((pl < raw - 1e-9).mean()), err_raw=err_raw.mean(),
                err_pooled=err_pl.mean(), prior_dom=float(np.mean([e["eb_shrunk"] for e in eb])), w_room=w["room"])


def scenarios(R, rng):
    nominal = [r for r in R if r["kind"] == "simulator" and abs(float(r["T"]) - 293) < 2]
    heated = [r for r in R if float(r["T"]) > 400]
    strained = [r for r in R if r["kind"] != "simulator" and float(r["T"]) < 400]
    none_q = [r for r in R if r.get("pred_quality") == "none"]
    wrong = [r for r in R if r["pred_specimen"] != r["specimen"]]
    def draw(pool_, n):
        return [pool_[i] for i in rng.integers(0, len(pool_), n)] if pool_ else []
    S = {"nominal": lambda: draw(nominal, 32), "heated": lambda: draw(heated, 32), "strained": lambda: draw(strained, 32),
         "mixed": lambda: draw(R, 32), "small": lambda: draw(R, 5),
         "outlier_heavy": lambda: draw(R, 22) + draw(none_q, 10), "wrong_material": lambda: draw(R, 24) + draw(wrong, 8)}
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        k = int(round(32 * f))
        S[f"composition_{f:.2f}"] = (lambda k=k: draw(nominal, k) + draw(strained + heated, 32 - k))
    return S, dict(nominal=len(nominal), heated=len(heated), strained=len(strained), none_quality=len(none_q), wrong=len(wrong))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "selection"
    froz = json.load(open(OUT / "frozen_choice.json"))
    cal = json.load(open(OUT / "calibration.json"))
    if which == "selection":
        R = B.run("v3", "v3", "val", tag="eval_v3", opts=froz["opts"], cal=cal) + B.run("v3", "v2archive", "cal", tag="eval_v3", opts=froz["opts"], cal=cal)
    else:
        R = B.run("v3", "v3", "fresh", tag="eval_v3", opts=froz["opts"], cal=cal) + B.run("v3", "v2archive", "test", tag="eval_v3", opts=froz["opts"], cal=cal)
    rng = pv.rng_for("v3-pool", which)
    S, sizes = scenarios(R, rng)
    out = dict(set=which, pool_sizes=sizes, n_batches=200, results={})
    for name, fn in S.items():
        res = [run_batch(b) for b in (fn() for _ in range(200)) if len(b) >= 2]
        if not res:
            continue
        d = np.array([x["pooled"] - x["raw"] for x in res])
        out["results"][name] = dict(raw=round(float(np.mean([x["raw"] for x in res])), 3), pooled=round(float(np.mean([x["pooled"] for x in res])), 3),
                                    delta_mean=round(float(d.mean()), 3), delta_p2_5=round(float(np.percentile(d, 2.5)), 3),
                                    delta_p97_5=round(float(np.percentile(d, 97.5)), 3), batches_worse=round(float((d < 0).mean()), 3),
                                    cases_worse=round(float(np.mean([x["worse"] for x in res])), 3),
                                    abs_err_raw=round(float(np.mean([x["err_raw"] for x in res])), 5),
                                    abs_err_pooled=round(float(np.mean([x["err_pooled"] for x in res])), 5),
                                    prior_dominated=round(float(np.mean([x["prior_dom"] for x in res])), 3),
                                    w_room=round(float(np.mean([x["w_room"] for x in res])), 3),
                                    adaptive=round(float(np.mean([x["adaptive"] for x in res])), 3),
                                    adaptive_delta=round(float(np.mean([x["adaptive"] - x["raw"] for x in res])), 3),
                                    adaptive_batches_worse=round(float(np.mean([x["adaptive"] < x["raw"] - 1e-9 for x in res])), 3),
                                    adaptive_on_rate=round(float(np.mean([x["adaptive_on"] for x in res])), 3))
        print(name, out["results"][name])
    pv.write_json(OUT / f"pool_validation_{which}.json", out)
