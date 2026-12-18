"""Validate the physical-range clip and the empirical-Bayes temperature prior (temctf/diffprior.py) on INDEPENDENT
simulated batches with known truth: the V2 blind diffraction results on the test split (results/bench/v2_blind__diff_test.csv).

Batches (each drawn from the test split; 100 random batches of 32 patterns, like the challenge):
  room      - only 293 K patterns
  mixed     - the natural mix of 293 / 650 / 1000 K and XYZ crystals (random a within +-2.5 %; NOT thermal: a hard
              case for the prior because their a is not on the thermal curve)
  heated    - only 650 / 1000 K patterns
  thermal_mixed - 293 / 650 / 1000 K, no XYZ
Metrics per batch: mean diffraction score of raw / clip / EB; then the mean and 95 % range over batches.
Writes results/diff_prior_validation.json.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, scoring
from temctf.diffprior import clip_physical, pool

rows = list(csv.DictReader(open(config.RESULTS / "bench" / "v2_blind__diff_test.csv")))
for r in rows:
    r["Tc"] = "xyz" if r["kind"] == "xyz" else ("293" if "_T293_" in r["field"] else "hot")


def evaluate(batch):
    cases = [dict(specimen=r["pred_specimen"], a_A=float(r["pred_a_A"]) if r["pred_a_A"] not in ("", "nan") else np.nan,
                  sigma_a=float(r["pred_sigma_a"]) if r["pred_sigma_a"] not in ("", "nan") else 0.01) for r in batch]
    eb, wts = pool(cases)
    pi = wts["free"]
    s_raw, s_clip, s_eb = [], [], []
    for r, c, e in zip(batch, cases, eb):
        t = dict(specimen=r["specimen"], a_A=r["a_A"])
        s_raw.append(scoring.score_diff(dict(specimen=c["specimen"], a_A=c["a_A"]), t))
        s_clip.append(scoring.score_diff(dict(specimen=c["specimen"], a_A=clip_physical(c["specimen"], c["a_A"])[0] if c["specimen"] in ("au", "si", "sto") else c["a_A"]), t))
        s_eb.append(scoring.score_diff(dict(specimen=c["specimen"], a_A=e["a_eb"]), t))
    return np.mean(s_raw), np.mean(s_clip), np.mean(s_eb), pi


if __name__ == "__main__":
    rng = np.random.default_rng(config.SEED)
    groups = {"room": [r for r in rows if r["Tc"] == "293"], "heated": [r for r in rows if r["Tc"] == "hot"],
              "thermal_mixed": [r for r in rows if r["Tc"] != "xyz"], "mixed_with_xyz": rows}
    out = {}
    for g, pool_rows in groups.items():
        R = np.array([evaluate([pool_rows[i] for i in rng.choice(len(pool_rows), 32, replace=False)]) for _ in range(100)])
        d = R[:, 2] - R[:, 0]
        out[g] = dict(n_rows=len(pool_rows), batches=100, raw=round(float(R[:, 0].mean()), 2), clip=round(float(R[:, 1].mean()), 2),
                      eb=round(float(R[:, 2].mean()), 2), eb_minus_raw_mean=round(float(d.mean()), 2),
                      eb_minus_raw_p2_5=round(float(np.percentile(d, 2.5)), 2), eb_minus_raw_p97_5=round(float(np.percentile(d, 97.5)), 2),
                      frac_batches_eb_worse=round(float((d < -1e-9).mean()), 3), free_weight_mean=round(float(R[:, 3].mean()), 3))
        print(g, out[g], flush=True)
    # whole-split batch (all 1500 at once) and per-condition whole sets
    for g, pool_rows in groups.items():
        r = evaluate(pool_rows)
        out[g]["whole_set"] = dict(raw=round(r[0], 2), clip=round(r[1], 2), eb=round(r[2], 2), free_weight=round(r[3], 3))
    json.dump(out, open(config.RESULTS / "diff_prior_validation.json", "w"), indent=1)
    print(json.dumps({g: v["whole_set"] for g, v in out.items()}, indent=1))
