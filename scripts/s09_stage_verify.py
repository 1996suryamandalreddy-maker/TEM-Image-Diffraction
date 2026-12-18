"""Phase 4a: stage / specimen-field verification for the challenge images (V1 verify_stage.py, extended).

For every challenge CTF image, with the V2 BLIND optics estimate (no twin input):
  1. compatibility z (low-passed NCC vs. null fields) against: the stage-(0,0) field, the same field displaced by
     0.02 ... 5 nm, the 8 neighbouring gold tiles, carbon-only fields, synthetic gold fields;
  2. sub-pixel phase-correlation shift between the image and the (0,0) twin image;
  3. mismatch tests on the (0,0) field: the image rotated (0.5-10 deg), rescaled (+-0.5-2 %), shifted (0.5-3 px) or
     blurred by drift (2-6 px) -> z and the twin's reduced chi^2 after local refinement (does the quality check flag it?).
Output: results/stage_verify.json, figures/stage_verify.png.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import numpy as np
from temctf import config

FIELDS = {"challenge (0,0)": ["ch_0_0"],
          "displaced 0.02 nm": ["disp_0.02"], "displaced 0.05 nm": ["disp_0.05"], "displaced 0.1 nm": ["disp_0.1"],
          "displaced 0.25 nm": ["disp_0.25"], "displaced 0.5 nm": ["disp_0.5"], "displaced 1 nm": ["disp_1.0"],
          "displaced 2 nm": ["disp_2.0"], "displaced 5 nm": ["disp_5.0"],
          "neighbour gold tiles": None, "carbon-only fields": None, "synthetic gold": None}
MISMATCH = [("rotate", 0.5), ("rotate", 2.0), ("rotate", 10.0), ("scale", 0.005), ("scale", 0.02), ("shift", 0.5),
            ("shift", 3.0), ("drift", 2.0), ("drift", 6.0)]


def one(c):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from scipy import ndimage
    from temctf import datasets, methods
    from temctf.physics import polar_to_cart
    from temctf.twin import compatibility, fit_local
    F = {}
    def fld(f):
        if f not in F:
            F[f] = datasets.field(f)
        return F[f]
    y = np.load(config.DATA / c["file"])["image"].astype(float)
    poisson = c["counts_per_px"] != "noise-free"
    b = methods.get("v2_blind")(y, {"field": "ch_0_0"})
    nulls = [fld(f) for f in datasets.tem_fields("au_cal_")[:4]]
    groups = {"neighbour gold tiles": datasets.tem_fields("nb_"), "carbon-only fields": datasets.tem_fields("au_test_")[:4],
              "synthetic gold": datasets.tem_fields("xyzg_test_")[:4]}
    out = {"case": c["case"], "dose": c["counts_per_px"], "blind": {k: b[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")}, "z": {}}
    for g, ids in FIELDS.items():
        ids = ids or groups[g]
        zs = [compatibility(fld(f), y, b, nulls)["z"] for f in ids]
        out["z"][g] = float(np.max(zs))
    comp = compatibility(fld("ch_0_0"), y, b, nulls)
    out["shift_px"] = comp["shift_px"]
    # mismatch tests (image perturbed; field = challenge field)
    out["mismatch"] = {}
    Ax, Ay = polar_to_cart(b["astigmatism_nm"], b["astigmatism_deg"])
    for kind, lv in MISMATCH:
        rng = np.random.default_rng(0)
        if kind == "rotate":
            yp = ndimage.rotate(y, lv, reshape=False, order=1, mode="reflect")
        elif kind == "scale":
            z = 1 + lv; cc = (np.array(y.shape) - 1) / 2
            yp = ndimage.affine_transform(y, np.eye(2) / z, offset=cc - cc / z, order=1, mode="reflect")
        elif kind == "shift":
            yp = ndimage.shift(y, (lv, 0), order=1, mode="reflect")
        else:
            yp = np.mean([ndimage.shift(y, (0, t), order=1, mode="reflect") for t in np.linspace(-lv / 2, lv / 2, 9)], axis=0)
        if poisson:
            yp = np.round(np.clip(yp, 0, None))   # keep integer counts (interpolation smooths the noise: chi2 < 1 expected)
        cz = compatibility(fld("ch_0_0"), yp, b, nulls)
        r = fit_local(fld("ch_0_0"), yp, (b["defocus_nm"], Ax, Ay), poisson)
        out["mismatch"][f"{kind} {lv}"] = dict(z=cz["z"], chi2=r.chi2_red, df=r.defocus_nm)
    r0 = fit_local(fld("ch_0_0"), y, (b["defocus_nm"], Ax, Ay), poisson)
    out["chi2_unperturbed"] = r0.chi2_red
    return out


if __name__ == "__main__":
    C = [c for c in csv.DictReader(open(config.CASES_CSV)) if c["part"] == "ctf"]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one, C))
    json.dump(res, open(config.RESULTS / "stage_verify.json", "w"), indent=1, default=float)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    names = list(FIELDS)
    Z = np.array([[r["z"][g] for g in names] for r in res])
    ax[0].boxplot(Z, vert=False, labels=names)
    ax[0].axvline(8, color="r", ls="--", label="compatibility threshold z = 8")
    ax[0].set_xlabel("compatibility z (low-passed NCC vs. null fields), blind optics"); ax[0].legend(); ax[0].set_xscale("symlog")
    mm = list(res[0]["mismatch"])
    X = np.array([[r["mismatch"][m]["chi2"] for m in mm] for r in res if r["dose"] != "noise-free"])
    ax[1].boxplot(X, vert=False, labels=mm)
    ax[1].axvline(1, color="k", lw=0.5)
    ax[1].set_xlabel("twin reduced chi^2 after local fit (Poisson cases; unperturbed ~ 1)")
    ax[1].set_title("image perturbations on the challenge field")
    plt.tight_layout(); plt.savefig(config.FIG / "stage_verify.png", dpi=110)
    for g in names:
        v = Z[:, names.index(g)]
        print(f"{g:24s} z median {np.median(v):8.1f}  min {v.min():8.1f}  max {v.max():8.1f}  compatible {np.mean(v >= 8):.2f}")
    for m in mm:
        z = [r["mismatch"][m]["z"] for r in res]; ch = [r["mismatch"][m]["chi2"] for r in res if r["dose"] != "noise-free"]
        print(f"{m:14s} z median {np.median(z):7.1f}   chi2 median {np.median(ch):.3f}")
    print("unperturbed chi2 median", np.median([r["chi2_unperturbed"] for r in res if r["dose"] != "noise-free"]))
