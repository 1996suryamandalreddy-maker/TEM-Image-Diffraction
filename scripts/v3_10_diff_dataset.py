"""V3 diffraction dataset (new version; the V2 archive data/datasets/diff.csv is kept unchanged as a regression set).

Independent PARENT structures (XYZ, own seed each: provenance.seed_for('v3-diff', split, family, i)) are split into
  cal    calibration of bias, uncertainty and confidence
  val    method selection and ablations
  fresh  frozen independent evaluation (choices are frozen in results/v3/diff/frozen_choice.json BEFORE it is scored)
Every variant of a parent (temperature, carbon thickness, camera length, dose) stays in the parent's split; groups are
the parents. Families cover strong and genuinely weak examples of all three materials:
  au_110      Au grains, [110] along the beam, random in-plane rotation (like TEM-view's own gold)
  au_rand     Au grains with random 3D orientations (many grains off any zone)
  au_weak     1-3 small Au grains (r 5-10 Å) on carbon
  si_zone     Si crystal, zone [110] / [100] / [111] / [211]
  si_weak     small or thin Si crystal
  sto_zone    SrTiO3 crystal, zone [001] / [110] / [111]
  sto_weak    small or thin SrTiO3 crystal
Lattice parameters: literature x (1 +- 2.5 %) ('strain'); one heated variant (650 or 1000 K) per parent, label
a (1 + eps) with eps reported by the simulator. Labels are checked against the written structure (nearest-neighbour
estimate, header JSON) and the simulator manifest; inconsistent pairs are rejected, never relabelled.
    python scripts/v3_10_diff_dataset.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, provenance as pv, simulate, xyzgen

import os
# TEMCTF_V3DIFF_ROOT: build into another folder (isolated rebuild / determinism check) instead of data/v3/diff
ROOT = Path(os.environ.get("TEMCTF_V3DIFF_ROOT", config.CACHE / "v3" / "diff"))
XYZ, FIELDS = ROOT / "xyz", ROOT / "fields"
A0 = config.A_LIT
N_PARENTS = {"cal": 4, "val": 4, "fresh": 6}
FAMILIES = ["au_110", "au_rand", "au_weak", "si_zone", "si_weak", "sto_zone", "sto_weak"]
ZONES = {"si": [(1, 1, 0), (1, 0, 0), (1, 1, 1), (2, 1, 1)], "sto": [(0, 0, 1), (1, 1, 0), (1, 1, 1)]}
LS = (600, 800, 1000, 1500, 2000)
DOSES = ("20", "50", "200", "1000", "noise-free")


def make_parent(split, fam, i):
    rng = pv.rng_for("v3-diff", split, fam, i, "structure")
    spec = fam.split("_")[0]
    a = round(A0[spec] * (1 + pv.rng_for("v3-diff", split, fam, i, "lattice").uniform(-0.025, 0.025)), 4)
    meta = dict(spec=spec, family=fam, split=split, index=i, a=a)
    if fam == "au_110":
        P, sym, g = xyzgen.grains(rng, "au", a, n=int(rng.integers(6, 12)), r_range=(10, 25), orient="zone", zone=(1, 1, 0))
        meta.update(grains=len(g))
    elif fam == "au_rand":
        P, sym, g = xyzgen.grains(rng, "au", a, n=int(rng.integers(6, 12)), r_range=(10, 25), orient="random")
        meta.update(grains=len(g))
    elif fam == "au_weak":
        P, sym, g = xyzgen.grains(rng, "au", a, n=int(rng.integers(1, 4)), r_range=(5, 10), orient="random")
        meta.update(grains=len(g))
    else:
        zones = ZONES[spec]
        zone = zones[int(rng.integers(len(zones)))]
        rot = float(rng.uniform(0, 360))
        R = xyzgen.zone_rotation(zone, rot)
        if fam.endswith("weak"):
            small = rng.random() < 0.5
            half, thick = (float(rng.uniform(12, 20)), 60.0) if small else (60.0, float(rng.uniform(10, 25)))
        else:
            half, thick = 60.0, 100.0
        P, sym = xyzgen.crystal_slab(spec, a, R, half_xy=half, thick=thick)
        # carbon anchors keep the centroid on the stage origin
        corners = np.array([[-60, -60, 0], [60, -60, 0], [-60, 60, 0], [60, 60, 0]]) * 1.02
        P = np.concatenate([P - P.mean(0) * [1, 1, 0], np.repeat(corners, 2, axis=0)]); sym = list(sym) + ["C"] * 8
        meta.update(zone=list(zone), rot_deg=round(rot, 2), half_xy=round(half, 1), thick_A=round(thick, 1))
    return P, sym, meta


def build():
    XYZ.mkdir(parents=True, exist_ok=True)
    parents, rejected, jobs = [], [], []
    for split, n in N_PARENTS.items():
        for fam in FAMILIES:
            for i in range(n):
                pid = f"v3{split}_{fam}_{i}"
                path = XYZ / f"{pid}.xyz"
                P, sym, meta = make_parent(split, fam, i)
                meta["id"] = pid
                header = json.dumps(meta, separators=(",", ":"))
                if path.exists():   # cached: must hold exactly the structure this seed generates
                    _, _, hdr = xyzgen.read_xyz(path)
                    if hdr != header:
                        raise RuntimeError(f"{path.name}: cached header differs from the seeded parent - refusing to reuse")
                else:
                    xyzgen.write_xyz(path, P, sym, header)
                P2, sym2, hdr = xyzgen.read_xyz(path)
                h = json.loads(hdr)
                a_nn = xyzgen.nn_lattice_estimate(P2, sym2, h["spec"])
                ok = abs(h["a"] - meta["a"]) < 1e-9 and np.isfinite(a_nn) and abs(a_nn - h["a"]) < 2e-3
                rec = dict(meta, a_nn=round(float(a_nn), 5), xyz_sha256=pv.sha256_file(path), atoms=len(sym2))
                if not ok:
                    rejected.append(rec); continue
                parents.append(rec)
                trng = pv.rng_for("v3-diff", split, fam, i, "conditions")
                heated = int(trng.choice([650, 1000]))
                for T in (293, heated):
                    th = int(trng.choice([5, 15, 30]))
                    jobs.append(dict(id=f"{pid}_T{T}", mode="diff", xyz_file=str(path), thickness_nm=th, temperature_K=T,
                                     parent=pid))
    man = simulate.dump([{k: v for k, v in j.items() if k != "parent"} for j in jobs], FIELDS)
    rows = []
    for j in jobs:
        p = next(q for q in parents if q["id"] == j["parent"])
        m = man[j["id"]]
        a_true = round(p["a"] * (1 + m["eps"]), 6)
        rr = pv.rng_for("v3-diff", j["id"], "rows")
        for L in LS:
            dose = DOSES[int(rr.integers(len(DOSES)))]
            rows.append(dict(case=f"{j['id']}_L{L}", field=j["id"], parent=p["id"], split=p["split"], family=p["family"],
                             kind="xyz-v3", specimen=p["spec"], a_A=a_true, a_written=p["a"], eps=m["eps"], T=round(m["T"], 1),
                             carbon_nm=j["thickness_nm"], L_mm=L, dose=dose, seed=pv.seed_for("v3-diff", j["id"], L, "noise"),
                             zone="-".join(map(str, p["zone"])) if "zone" in p else ("110" if p["family"] == "au_110" else "random")))
    pv.write_csv(ROOT / "rows.csv", rows)
    rep = dict(parents=len(parents), rejected=rejected, fields=len(jobs), rows=len(rows),
               by_split={s: sum(r["split"] == s for r in rows) for s in N_PARENTS},
               parents_by_split={s: sum(p["split"] == s for p in parents) for s in N_PARENTS},
               rows_sha256=pv.sha256_file(ROOT / "rows.csv"), parent_records=parents)
    pv.write_json(ROOT / "build_report.json", rep)
    print({k: v for k, v in rep.items() if k != "parent_records"})
    return rep


if __name__ == "__main__":
    build()
