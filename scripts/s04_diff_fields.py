"""Phase 2c: diffraction validation fields + labelled pattern dataset.

TEM-view's specimens are finite (radius 25 nm, centred at the stage origin): Si is crystalline for x < ~0 (SiO2 to
the right), SrTiO3 is a Sigma-5 bicrystal with the boundary at x = 0, gold particles lie within +-20 nm. Positions are
therefore chosen INSIDE each specimen (the selected-area field is ~12.8 nm wide), at three temperatures (thermal
expansion: truth a = a0 (1 + eps), eps from TEM-view's thermalStrain) and two thicknesses.
Independent crystals: XYZ structures written by temctf.xyzgen with RANDOM lattice parameters (literature +-2.5 %) and
random in-plane rotations, loaded through TEM-view's load_xyz (its own multislice + detector).
Split by field: 'cal' (threshold/temperature calibration) and 'test'.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import numpy as np
from temctf import config, simulate, xyzgen
from temctf.datasets import DS

OUT = config.CACHE / "fields_diff"
XYZ = config.CACHE / "xyz"
rng = np.random.default_rng(config.SEED + 11)
POS = {
    "au": {"cal": [(13, 0), (0, 13), (13, 13), (-13, 13)], "test": [(-13, 0), (0, -13), (-13, -13), (13, -13)]},
    "si": {"cal": [(-10, 0), (-12, 10), (-16, -6)], "test": [(-10, -10), (-14, 6), (-9, 14)]},
    "sto": {"cal": [(-10, 0), (10, 5), (0, 10)], "test": [(10, -8), (-12, 8), (0, -12)]},
}
jobs, meta = [], {}
for sp, splits in POS.items():
    for split, plist in splits.items():
        for (x, y) in plist:
            for T in (293, 650, 1000):
                for th in (15, 40):
                    fid = f"{sp}_{x}_{y}_T{T}_t{th}"
                    jobs.append(dict(id=fid, mode="diff", spec=sp, stage_nm=[x, y], temperature_K=T, thickness_nm=th))
                    meta[fid] = dict(spec=sp, split=split, kind="simulator")
for sp, gen in (("si", xyzgen.si_slab), ("sto", xyzgen.sto_slab), ("au", None)):
    for i in range(8):
        split = "cal" if i < 3 else "test"
        a = round(float(xyzgen_a := A0 * (1 + rng.uniform(-0.025, 0.025))), 4) if (A0 := {"au": 4.078, "si": 5.431, "sto": 3.905}[sp]) else None
        rot = float(rng.uniform(0, 90))
        fid = f"xyz{sp}_{i}"
        path = XYZ / f"d_{fid}.xyz"
        if sp == "au":
            P, sym = xyzgen.au_poly(rng, a=a)
        else:
            P, sym = gen(a=a, rot_deg=rot)
        if path.exists() and f"a={a} " not in path.read_text().splitlines()[1]:
            raise RuntimeError(f"Stale lattice metadata in {path}")
        if not path.exists():
            xyzgen.write_xyz(path, P, sym, f"{fid}: {sp} a={a} rot={rot:.1f}")
        jobs.append(dict(id=fid, mode="diff", xyz_file=str(path.resolve()), thickness_nm=5))
        meta[fid] = dict(spec=sp, split=split, kind="xyz", a_true=a)

if __name__ == "__main__":
    import shutil
    m = simulate.dump(jobs, OUT, verbose=False)
    print(len(m), "diffraction fields")
    # dataset rows: every field x camera length x dose (seeded)
    rows = []
    rr = np.random.default_rng(config.SEED + 12)
    for fid, md in meta.items():
        mm = m[fid]
        if md["kind"] == "simulator":
            a_true = round(mm["a0"] * (1 + mm["eps"]), 6)
        else:
            # the a written to the XYZ file; thermal strain at ~293 K is 0 (rounded to 1e-4) - checked below
            a_true = md["a_true"] * (1 + mm["eps"])
        for L in (600, 800, 1000, 1500, 2000):
            for dose in ("50", "200", "1000", "noise-free"):
                rows.append(dict(case=f"d-{len(rows):05d}", field=fid, split=md["split"], kind=md["kind"], specimen=md["spec"],
                                 a_A=round(a_true, 6), L_mm=L, dose=dose, seed=int(rr.integers(2**31)), T=round(mm["T"], 1),
                                 eps=mm["eps"], thick=mm.get("thick_nm", "")))
    DS.mkdir(parents=True, exist_ok=True)
    with open(DS / "diff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "labelled diffraction patterns;", sum(r["split"] == "test" for r in rows), "test")
