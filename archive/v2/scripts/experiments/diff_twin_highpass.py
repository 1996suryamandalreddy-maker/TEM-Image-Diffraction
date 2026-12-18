"""Experiment: twin diffraction scale fit on the high-passed pattern (Bragg spots) instead of the full Poisson likelihood.
Motivation: on heated gold the full-likelihood twin locks onto the carbon support's diffuse/speckle signal (which does not
expand with the gold lattice) and returns a ~ a0. Tested on heated (650/1000 K) test-split patterns, templates at 293 K."""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from scipy.optimize import minimize_scalar
from temctf import config
from temctf.diffbench import render
from temctf.diffraction import render_detector
from s14_diff_twin import template

def hp(x):
    return x - median_filter(x, size=9)

KMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30     # 1/A: exclude the low-k particle-shape (SAXS) region


def fit(y, fid, kpp):
    m, I = template(fid)
    x = (np.arange(y.shape[0]) - y.shape[0] / 2 + 0.5) * kpp
    M = (np.hypot(*np.meshgrid(x, x)) > KMIN).astype(float)
    Y = hp(gaussian_filter(y, 0.7)) * M; Y = Y / np.linalg.norm(Y)
    def f(s):
        R = hp(gaussian_filter(render_detector(I, m["dk"], kpp * s), 0.7)) * M
        return -float((R * Y).sum() / (np.linalg.norm(R) + 1e-12))
    g = np.arange(0.975, 1.0251, 0.001); v = [f(s) for s in g]; i = int(np.argmin(v))
    r = minimize_scalar(f, bounds=(g[max(i-1,0)], g[min(i+1,len(g)-1)]), method="bounded", options={"xatol": 1e-7})
    return float(r.x), float(r.fun)

if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(config.CACHE / "datasets/diff.csv")) if r["split"] == "test" and r["kind"] == "simulator"
            and r["specimen"] == "au" and not r["field"].split("_T")[1].startswith("293")]
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    E = []
    for r in rows[::every]:
        y, kpp = render(r)
        pos, rest = r["field"].split("_T"); th = rest.split("_t")[1]
        s, v = fit(y, f"{pos}_T293_t{th}", kpp)
        a = 4.078 * s; E.append(a - float(r["a_A"]))
        print(r["field"], r["L_mm"], r["dose"], "truth %.4f twin_hp %.4f err %+.4f ncc %.3f" % (float(r["a_A"]), a, a - float(r["a_A"]), -v), flush=True)
    E = np.array(E); print("n", len(E), "MAE %.4f bias %+.4f p95 %.4f" % (np.abs(E).mean(), E.mean(), np.percentile(np.abs(E), 95)))
