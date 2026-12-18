"""Stress tests outside the challenge's range: overfocus (sign), very near focus, large astigmatism. dose 200."""
import sys, json, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from twin_model import TwinTEM
from blind_ctf import BlindCTF
from simgen import tem
ROOT = Path(__file__).resolve().parents[1]
bias = json.load(open(ROOT / "runs/blind_bias.json"))["df_bias_nm"]
M = TwinTEM(ROOT / "runs/val_fields/exit_81_64.json"); B = BlindCTF(); t = tem(); rng = np.random.default_rng(7)
sets = {"overfocus +20..+150": lambda: (rng.uniform(20, 150), rng.uniform(0, 30)),
        "near focus -20..0": lambda: (rng.uniform(-20, 0), rng.uniform(0, 30)),
        "large astig 40..60 nm": lambda: (rng.uniform(-150, -20), rng.uniform(40, 60)),
        "very underfocus -400..-200": lambda: (rng.uniform(-400, -200), rng.uniform(0, 40))}
rows = []
for name, gen in sets.items():
    for _ in range(8):
        df, A = gen(); th = rng.uniform(0, 180)
        I = M.image(df, A, th); y = rng.poisson(I / I.mean() * 200).astype(np.float32)
        b = B.fit(y, df_range=(-450, 200), A_max=70); r = t.fit_ctf_image(y, 0.892857, 200, 1.2)
        rows.append(dict(set=name, df=round(df, 1), A=round(A, 1), blind_df=round(b["defocus_nm"] - bias, 1), blind_A=round(b["astigmatism_nm"], 1),
                         ref_df=r["defocus_nm"], ref_A=r["astigmatism_nm"]))
        print(rows[-1], flush=True)
with open(ROOT / "report/stress.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for name in sets:
    R = [r for r in rows if r["set"] == name]
    ok = lambda k, ka: np.mean([abs(r[k] - r["df"]) < 5 and abs(r[ka] - r["A"]) < 3 for r in R])
    sign = lambda k: np.mean([np.sign(r[k]) == np.sign(r["df"]) for r in R])
    print(f"{name}: within tol blind {ok('blind_df','blind_A'):.2f} ref {ok('ref_df','ref_A'):.2f} | sign right blind {sign('blind_df'):.2f} ref {sign('ref_df'):.2f}")
