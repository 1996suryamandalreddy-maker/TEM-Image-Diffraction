"""Phase 2a: dump simulator specimen fields for validation (checkpointed; re-run resumes).

TEM fields (data/fields_tem):
  ch_0_0                     the challenge field (stage 0,0) - used only by the twin method
  au_{split}_{i}             60 new random gold-on-carbon fields, split by FIELD into cal / val / test (20 each)
  au_t{5,30,50}_{i}          thickness variants (4 fields each)
  apo_{i}, gr_{i}            other specimens (amorphous ice + protein; graphene) (3 fields each)
  disp_{dx}                  challenge field displaced by dx nm (compatibility-test sensitivity)
  nb_{x}_{y}                 the 8 gold-bearing 20-nm tiles around the challenge tile (TEM-view's own particles, none
                             shared with the challenge tile; the simulator's gold lies within +-20 nm of the origin, so
                             random far fields - au_* - are amorphous carbon only: a V2 finding)
  xyzg_{split}_{i}           synthetic gold-on-carbon (fcc [110] spheres, r 7-29 A, 11 per field, temctf.xyzgen) on
                             TEM-view's carbon support, 15 nm: cal 8 / val 6 / test 8
  xyzv_{kind}_{i}            particle-distribution variants: dense, sparse, small, large (3 each)
Diffraction (data/fields_diff):
  {spec}_s{i}_T{T}_t{thick}  au/si/sto at 4 stage positions x 3 temperatures (293/650/1000 K) x 2 thicknesses
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, simulate

rng = np.random.default_rng(config.SEED)
OUT_T = config.CACHE / "fields_tem"
OUT_D = config.CACHE / "fields_diff"


def stage():
    while True:
        p = rng.uniform(-600, 600, 2).round(2)
        if np.hypot(*p) > 30:
            return p.tolist()


jobs = [dict(id="ch_0_0", mode="tem", spec="au", stage_nm=[0, 0])]
for split in ("cal", "val", "test"):
    for i in range(20):
        jobs.append(dict(id=f"au_{split}_{i:02d}", mode="tem", spec="au", stage_nm=stage()))
for t in (5, 30, 50):
    for i in range(4):
        jobs.append(dict(id=f"au_t{t}_{i}", mode="tem", spec="au", stage_nm=stage(), thickness_nm=t))
for sp in ("apo", "gr"):
    for i in range(3):
        jobs.append(dict(id=f"{sp}_{i}", mode="tem", spec=sp, stage_nm=stage()))
for dx in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
    jobs.append(dict(id=f"disp_{dx}", mode="tem", spec="au", stage_nm=[dx, 0]))

from temctf import xyzgen
XYZ = config.CACHE / "xyz"
XYZ.mkdir(parents=True, exist_ok=True)
NB = {"cal": [(20, 0), (0, 20), (20, 20), (-20, -20)], "test": [(-20, 0), (0, -20), (-20, 20), (20, -20)]}
for split, pos in NB.items():
    for x, y in pos:
        jobs.append(dict(id=f"nb_{split}_{x}_{y}", mode="tem", spec="au", stage_nm=[x, y]))
xr = np.random.default_rng(config.SEED + 7)
VARIANTS = {"g": dict(n=11, r_range=(7, 29)), "dense": dict(n=22, r_range=(5, 15)), "sparse": dict(n=4, r_range=(10, 25)),
            "small": dict(n=25, r_range=(4, 9)), "large": dict(n=5, r_range=(25, 40))}
for kind, split, count in [("g", "cal", 8), ("g", "val", 6), ("g", "test", 8), ("dense", "", 3), ("sparse", "", 3), ("small", "", 3), ("large", "", 3)]:
    for i in range(count):
        fid = f"xyzg_{split}_{i}" if kind == "g" else f"xyzv_{kind}_{i}"
        path = XYZ / f"{fid}.xyz"
        P, sym, parts = xyzgen.specimen(xr, **VARIANTS[kind])
        if not path.exists():
            xyzgen.write_xyz(path, P, sym, f"{fid}: {len(parts)} gold particles")
        jobs.append(dict(id=fid, mode="tem", xyz_file=str(path.resolve()), thickness_nm=15))

djobs = []
for sp in config.SPECIMENS:
    for i in range(4):
        st = [0, 0] if i == 0 else stage()
        for T in (293, 650, 1000):
            for th in (15, 40):
                djobs.append(dict(id=f"{sp}_s{i}_T{T}_t{th}", mode="diff", spec=sp, stage_nm=st, temperature_K=T, thickness_nm=th))

if __name__ == "__main__":
    m = simulate.dump(jobs, OUT_T, verbose=True)
    print(len(m), "TEM fields")
    m = simulate.dump(djobs, OUT_D, verbose=True)
    print(len(m), "diffraction fields")
