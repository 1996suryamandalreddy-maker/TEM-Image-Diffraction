"""Phase 2b: define the labelled CTF datasets (seeded rows; images are rendered on demand).

Splits are by specimen FIELD (no field appears in two splits). All three use GOLD-ON-CARBON fields: TEM-view's own
gold tiles next to the challenge tile (nb_*) and synthetic gold-on-carbon structures on TEM-view's carbon (xyzg_*).
(TEM-view's random far fields au_* contain no gold - they are used as the 'carbon only' specimen group.)
  cal      calibration (bias, uncertainty inflation, confidence thresholds)      nb_cal 4 + xyzg_cal 8, 4 doses x 60 = 240
  val      model selection / ablations                                           xyzg_val 6, 4 doses x 30 = 120
  test     final held-out numbers, challenge-like distribution                   nb_test 4 + xyzg_test 8, 4 doses x 60 = 240
Stress sets (all on TEST fields unless noted):
  dose     5,10,25,50,100,200,500,1000, noise-free                                9 x 20 = 180
  defocus  -400..+150 nm incl. 0 and overfocus, dose 200                          110
  astig    A1 in {0,0.25,0.5,1,2,3,5,10,20,40,60} nm, axes incl. ~0/180 deg       110
  specimen carbon-only t=5/15/30/50 nm, gold-distribution variants, apoferritin-in-ice, graphene; dose 200/1000/nf
  imperf   readout noise, MTF blur, drift, rotation, pixel scale error, contamination; dose 200
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, datasets

rng = np.random.default_rng(config.SEED + 1)
DOSES = ["50", "200", "1000", "noise-free"]


def row(name, i, fid, df, A, ang, dose, perturb="", level="", group=""):
    return dict(case=f"{name}-{i:04d}", field=fid, defocus_nm=round(float(df), 4), astigmatism_nm=round(float(A), 4),
                astigmatism_deg=round(float(ang) % 180, 4), dose=dose, seed=int(rng.integers(2**31)), perturb=perturb,
                level=level, group=group or dose)


def challenge_like(name, fields, per_dose):
    rows, i = [], 0
    for dose in DOSES:
        for _ in range(per_dose):
            rows.append(row(name, i, rng.choice(fields), rng.uniform(-150, -20), rng.uniform(0, 40), rng.uniform(0, 180), dose)); i += 1
    return rows


cal_f = datasets.tem_fields("nb_cal_") + datasets.tem_fields("xyzg_cal_")
val_f = datasets.tem_fields("xyzg_val_")
test_f = datasets.tem_fields("nb_test_") + datasets.tem_fields("xyzg_test_")
assert not (set(cal_f) & set(val_f)) and not (set(cal_f) & set(test_f)) and not (set(val_f) & set(test_f))
sets = {"cal": challenge_like("cal", cal_f, 60), "val": challenge_like("val", val_f, 30), "test": challenge_like("test", test_f, 60)}

R, i = [], 0
for dose in ["5", "10", "25", "50", "100", "200", "500", "1000", "noise-free"]:
    for _ in range(20):
        R.append(row("dose", i, rng.choice(test_f), rng.uniform(-150, -20), rng.uniform(0, 40), rng.uniform(0, 180), dose)); i += 1
sets["dose"] = R

R, i = [], 0
for lo, hi, g in [(-400, -250, "strong underfocus"), (-250, -150, "underfocus"), (-20, -5, "near focus"), (-5, 5, "zero"),
                  (5, 50, "overfocus small"), (50, 150, "overfocus")]:
    for _ in range(18 if g != "zero" else 20):
        R.append(row("defocus", i, rng.choice(test_f), rng.uniform(lo, hi), rng.uniform(0, 20), rng.uniform(0, 180), "200", group=g)); i += 1
sets["defocus"] = R

R, i = [], 0
for A in [0, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40, 60]:
    for j in range(10):
        ang = [0.5, 179.5, 89.5, 45][j] if j < 4 else rng.uniform(0, 180)
        R.append(row("astig", i, rng.choice(test_f), rng.uniform(-150, -20), A, ang, "200", group=f"A={A}")); i += 1
sets["astig"] = R

R, i = [], 0
groups = {"carbon t=5nm": datasets.tem_fields("au_t5_"), "carbon t=15nm": datasets.tem_fields("au_test_"),
          "carbon t=30nm": datasets.tem_fields("au_t30_"), "carbon t=50nm": datasets.tem_fields("au_t50_"),
          "gold dense small": datasets.tem_fields("xyzv_dense_"), "gold sparse": datasets.tem_fields("xyzv_sparse_"),
          "gold many tiny": datasets.tem_fields("xyzv_small_"), "gold few large": datasets.tem_fields("xyzv_large_"),
          "apoferritin in ice": datasets.tem_fields("apo_"), "graphene": datasets.tem_fields("gr_")}
for g, fl in groups.items():
    for dose in ["200", "1000", "noise-free"]:
        for _ in range(10):
            R.append(row("specimen", i, rng.choice(fl), rng.uniform(-150, -20), rng.uniform(0, 40), rng.uniform(0, 180), dose, group=f"{g} @ {dose}")); i += 1
sets["specimen"] = R

R, i = [], 0
for kind, levels in [("readout", [2, 5, 10]), ("blur", [0.5, 1.0, 1.5]), ("drift", [1, 3, 6]), ("rotate", [0.5, 2, 10]),
                     ("scale", [-0.02, 0.01, 0.02]), ("contamination", [0.2, 0.5, 1.0])]:
    for lv in levels:
        for _ in range(10):
            R.append(row("imperf", i, rng.choice(test_f), rng.uniform(-150, -20), rng.uniform(0, 40), rng.uniform(0, 180), "200",
                         perturb=kind, level=lv, group=f"{kind} {lv}")); i += 1
sets["imperf"] = R

if __name__ == "__main__":
    for k, v in sets.items():
        print(k, len(v), datasets.write(k, v))
