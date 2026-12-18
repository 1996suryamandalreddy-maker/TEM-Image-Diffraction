"""Labelled validation set like part A, but on specimen fields the challenge does not use (stage != 0,0).
runs/val/cases.csv + truth.csv + npz images. Noise: Poisson(dose * I / mean(I)), as the challenge's counts."""
import csv, glob, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from twin_model import TwinTEM
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "runs/val"; (out / "ctf").mkdir(parents=True, exist_ok=True)
fields = [f for f in sorted(glob.glob(str(ROOT / "runs/val_fields/exit_*.json"))) if not f.endswith("exit_0_0.json")]
models = [TwinTEM(f) for f in fields]
rng = np.random.default_rng(2026)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
cases, truth = [], []
i = 0
for dose in ["50", "200", "1000", "noise-free"]:
    for _ in range(N):
        m = rng.integers(len(models))
        df, A, th = rng.uniform(-150, -20), rng.uniform(0, 40), rng.uniform(0, 180)
        I = models[m].image(df, A, th)
        y = I if dose == "noise-free" else rng.poisson(I / I.mean() * float(dose)).astype(np.float32)
        name = f"val-{i:03d}"; i += 1
        np.savez_compressed(out / "ctf" / f"{name}.npz", image=np.asarray(y, np.float32))
        cases.append(dict(case=name, part="ctf", file=f"ctf/{name}.npz", kV=200, Cs_mm=1.2, pixel_A=0.892857, counts_per_px=dose, camera_length_mm="", k_per_px_invA=""))
        truth.append(dict(case=name, defocus_nm=round(df, 3), astigmatism_nm=round(A, 3), astigmatism_deg=round(th, 3), specimen="", a_A="", field=Path(fields[m]).stem))
for fn, rows in [("cases.csv", cases), ("truth.csv", truth)]:
    with open(out / fn, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(cases), "cases in", out)
