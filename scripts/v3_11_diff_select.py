"""Select and FREEZE the V3 diffraction configuration from SELECTION results only (V3 val + V2-archive cal).

Reads the variant runs written by scripts/experiments/v3_diff_quick.py (results/v3/diff/bench/sel_<name>__*.csv),
ranks them by the mean of the two sets' official scores (each set weighted equally, so the 1380-row archive does not
swamp the 280-row V3 set), and writes results/v3/diff/frozen_choice.json together with the ranking. The fresh test
split has not been scored when this runs (v3_13 refuses to run without the frozen file; the file records its own hash
in evaluation.json). Pooling default: decided afterwards from pool_validation_selection.json (v3_14 selection) and
added to the frozen file by `--pool on|off` BEFORE the fresh evaluation.
    python scripts/v3_11_diff_select.py              # rank + freeze method options
    python scripts/v3_11_diff_select.py --pool off   # record the pooling decision
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, provenance as pv

OUT = config.RESULTS / "v3" / "diff"
BENCH = OUT / "bench"


def load(name, ds):
    p = BENCH / f"sel_{name}__{ds}.csv"
    m = BENCH / f"sel_{name}__{ds}.meta.json"
    if not p.exists() or not m.exists():
        return None, None
    R = list(csv.DictReader(open(p, encoding="utf-8")))
    return R, json.load(open(m))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["on", "off"])
    ap.add_argument("--why", default="")
    a = ap.parse_args()
    fz = OUT / "frozen_choice.json"
    if a.pool:
        f = json.load(open(fz))
        f["pool"] = a.pool == "on"
        f["pool_reason"] = a.why
        f["pool_evidence"] = "results/v3/diff/pool_validation_selection.json"
        pv.write_json(fz, f)
        print("pool decision recorded:", f["pool"])
        sys.exit(0)
    names = sorted({p.name.split("__")[0][4:] for p in BENCH.glob("sel_*__*.csv")})
    rank = []
    for n in names:
        Rv, mv = load(n, "v3_val")
        Ra, ma = load(n, "v2archive_cal")
        if Rv is None or Ra is None:
            continue
        sv = float(np.mean([float(r["score"]) for r in Rv])); sa = float(np.mean([float(r["score"]) for r in Ra]))
        av = float(np.mean([r["pred_specimen"] == r["specimen"] for r in Rv])); aa = float(np.mean([r["pred_specimen"] == r["specimen"] for r in Ra]))
        rank.append(dict(name=n, opts=mv["opts"], v3_val_score=round(sv, 3), v2archive_cal_score=round(sa, 3), v3_val_acc=round(av, 4),
                         v2archive_cal_acc=round(aa, 4), objective=round((sv + sa) / 2, 3),
                         sec=round(float(np.mean([float(r["sec"]) for r in Rv + Ra])), 3)))
    rank.sort(key=lambda r: -r["objective"])
    # a variant without the observed-data fallback reproduces the forbidden "no spots => gold" default: measured, never chosen
    eligible = [r for r in rank if r["opts"].get("profile_fallback", True)]
    best = eligible[0]
    froz = dict(method="v3", opts=best["opts"], variant=best["name"], objective=best["objective"], pool=None,
                selection_sets=["v3 val", "v2archive cal"], ranking=rank,
                note="frozen before any fresh-split scoring; do not tune further on the fresh split")
    pv.write_json(fz, froz)
    for r in rank:
        print(f"{r['name']:<16} obj {r['objective']:7.3f}  v3val {r['v3_val_score']:7.3f} ({r['v3_val_acc']:.3f})  "
              f"arch-cal {r['v2archive_cal_score']:7.3f} ({r['v2archive_cal_acc']:.3f})  {r['opts']}")
    print("FROZEN:", best["name"], best["opts"])
