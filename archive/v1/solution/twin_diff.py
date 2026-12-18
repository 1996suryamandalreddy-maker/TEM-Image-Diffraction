"""Part B by analysis-by-synthesis: identify the specimen and measure its lattice parameter.

The twin's internal diffraction intensity of each candidate specimen (512 x 512, dump_diff.mjs) is resampled onto
the 256-pixel detector exactly as js/sim.js resampleDiff does (verified to 1e-7). A lattice scaled by s
(a = s * a0) puts every reflection at k / s, i.e. the detector samples the nominal intensity at k * s. The specimen and s are fitted by
Poisson maximum likelihood (intensity scale profiled out); a_A = s * a0.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from scipy.optimize import minimize_scalar
ROOT = Path(__file__).resolve().parents[1]
_INT = np.load(ROOT / "runs/diff_internal.npz")
LAM = 0.02507942208287545  # 200 kV, Å

A0 = {"au": 4.078, "si": 5.431, "sto": 3.905}  # TEM-view's lattice parameters (js/physics.js)
D = ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth/data"


def render(spec, kpp, s=1.0, W=256):
    """Detector pattern of `spec` with lattice scale s, for calibration kpp (1/Å per pixel)."""
    I, dk = _INT[spec].astype(np.float64), float(_INT["dk"])
    n = I.shape[0]
    f = (np.arange(W) - W / 2 + 0.5) * kpp * s / dk + n / 2
    x0 = np.floor(f).astype(int); a = f - x0
    ok = (x0 >= 0) & (x0 < n - 1); x0 = np.clip(x0, 0, n - 2)
    X0, Y0 = np.meshgrid(x0, x0); AX, AY = np.meshgrid(a, a)
    v = (I[Y0, X0] * (1 - AX) + I[Y0, X0 + 1] * AX) * (1 - AY) + (I[Y0 + 1, X0] * (1 - AX) + I[Y0 + 1, X0 + 1] * AX) * AY
    return np.where(ok[None, :] & ok[:, None], v, 0.0)


def nll(model, y, poisson):
    if poisson:
        mu = np.maximum(model * (y.sum() / model.sum()), 1e-12)
        return float((mu - y * np.log(mu)).sum())
    a = np.log1p(np.clip(model, 0, None) / model.mean()); b = np.log1p(np.clip(y, 0, None) / y.mean())
    a -= a.mean(); b -= b.mean()
    return float(-(a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()) * 1e6)


def fit_case(y, kpp, poisson):
    out = {}
    for sp in A0:
        f = lambda s: nll(render(sp, kpp, s), y, poisson)
        # coarse scan then bounded refinement
        ss = np.linspace(0.97, 1.03, 13)
        v = [f(s) for s in ss]
        j = int(np.argmin(v))
        r = minimize_scalar(f, bounds=(ss[max(j - 1, 0)], ss[min(j + 1, len(ss) - 1)]), method="bounded", options=dict(xatol=2e-5))
        out[sp] = (float(r.fun), float(r.x))
    best = min(out, key=lambda k: out[k][0])
    ranked = sorted(out.values())
    return dict(specimen=best, a_A=A0[best] * out[best][1], scale=out[best][1],
                margin=ranked[1][0] - ranked[0][0], **{f"nll_{k}": v[0] for k, v in out.items()})


def main():
    rows = []
    for c in csv.DictReader(open(D / "cases.csv")):
        if c["part"] != "diffraction":
            continue
        y = np.load(D / c["file"])["pattern"].astype(float)
        r = fit_case(y, float(c["k_per_px_invA"]), c["counts_per_px"] != "noise-free")
        row = dict(case=c["case"], dose=c["counts_per_px"], L=c["camera_length_mm"], specimen=r["specimen"],
                   a_A=round(r["a_A"], 5), scale=round(r["scale"], 6), margin=round(r["margin"], 1))
        rows.append(row); print(row, flush=True)
    with open(ROOT / "runs/twin_diff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
