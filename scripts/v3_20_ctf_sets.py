"""V3 CTF data: fresh independent gold-on-carbon fields + validation / fresh degradation sets.

Fresh fields (data/v3/fields_tem, ids v3f_*): synthetic gold-on-carbon (temctf.xyzgen.specimen, as V2's xyzg_*) with
their own stable seeds (provenance.seed_for('v3-ctf', i)), never used before V3. Datasets (data/datasets/):
  ctf_fresh      challenge-like (defocus -150..-20 nm, A 0..40 nm, doses 50/200/1000/noise-free), 8 fields x 30 rows
  imperf_val     degradations on V2's VALIDATION fields (xyzg_val_*): method selection for V3's blur / registration
  imperf_fresh   the same degradations on the fresh fields: confirmation, scored once after the choice is frozen
Degradations: readout 5, blur 1 / 1.5 / 2.5 px, drift 1 / 3 / 6 px, rigid shift 3 / 15 / 40 px, rotate 2 deg,
scale 0.02, contamination 0.5, plus a no-specimen noise control (dose 200).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, datasets, provenance as pv, simulate, xyzgen

OUT = config.CACHE / "v3" / "fields_tem"
XYZ = config.CACHE / "v3" / "xyz_tem"
N_FRESH = 8
KINDS = [("readout", 5), ("blur", 1.0), ("blur", 1.5), ("blur", 2.5), ("drift", 1), ("drift", 3), ("drift", 6),
         ("shift", 3), ("shift", 15), ("shift", 40), ("rotate", 2), ("scale", 0.02), ("contamination", 0.5), ("noise", 0)]


def fresh_fields():
    XYZ.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(N_FRESH):
        fid = f"v3f_{i}"
        path = XYZ / f"{fid}.xyz"
        if not path.exists():
            P, sym, parts = xyzgen.specimen(pv.rng_for("v3-ctf", i, "structure"), n=11, r_range=(7, 29))
            xyzgen.write_xyz(path, P, sym, f"{fid}: {len(parts)} gold particles (seed_for('v3-ctf', {i}, 'structure'))")
        jobs.append(dict(id=fid, mode="tem", xyz_file=str(path), thickness_nm=15))
    simulate.dump(jobs, OUT, chunk=4, verbose=True)
    return [j["id"] for j in jobs]


def rows_for(name, fields, kinds=None, per=10, doses=None):
    rng = pv.rng_for("v3-ctf-rows", name)
    R, i = [], 0
    def add(**kw):
        nonlocal i
        R.append(dict(case=f"{name}-{i:04d}", seed=int(rng.integers(2**31)), **kw)); i += 1
    if kinds is None:
        for dose in doses:
            for _ in range(per):
                add(field=str(rng.choice(fields)), defocus_nm=round(rng.uniform(-150, -20), 4), astigmatism_nm=round(rng.uniform(0, 40), 4),
                    astigmatism_deg=round(rng.uniform(0, 180), 4), dose=dose, perturb="", level="", group=dose)
    else:
        for kind, lv in kinds:
            for _ in range(per):
                add(field=str(rng.choice(fields)), defocus_nm=round(rng.uniform(-150, -20), 4), astigmatism_nm=round(rng.uniform(0, 40), 4),
                    astigmatism_deg=round(rng.uniform(0, 180), 4), dose="200", perturb=kind, level=lv, group=f"{kind} {lv}")
    return R


if __name__ == "__main__":
    fresh = fresh_fields()
    val = datasets.tem_fields("xyzg_val_")
    assert not set(fresh) & set(val)
    sets = {"ctf_fresh": rows_for("ctf_fresh", fresh, per=60, doses=["50", "200", "1000", "noise-free"]),
            "imperf_val": rows_for("imperf_val", val, KINDS, per=8),
            "imperf_fresh": rows_for("imperf_fresh", fresh, KINDS, per=8)}
    for k, v in sets.items():
        print(k, len(v), datasets.write(k, v))
