"""Seeded, labelled validation datasets rendered on demand from dumped specimen fields.

A dataset is a CSV of rows: case, field, defocus_nm, astigmatism_nm, astigmatism_deg, dose, seed, perturb, level.
render(row) -> image (float32, 224x224):
    I = TwinField(field).image(...)                 TEM-view image formation (verified to 1e-7)
    perturbation (before noise, physical order):    blur | drift | rotate | scale | contamination
    y = Poisson(dose * I / mean(I))                 as the challenge's counts (noise-free: y = I)
    readout: + Gaussian(0, level) counts after Poisson
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import config
from .simulate import load_manifest
from .twin import TwinField

FIELDS_TEM = config.CACHE / "fields_tem"
FIELDS_DIFF = config.CACHE / "fields_diff"
DS = config.CACHE / "datasets"


FIELDS_TEM_V3 = config.CACHE / "v3" / "fields_tem"     # V3 fresh fields (ids start with 'v3'), separate version


def _fdir(fid):
    return FIELDS_TEM_V3 if fid.startswith("v3") else FIELDS_TEM


@lru_cache(maxsize=96)
def field(fid):
    return TwinField.from_dump(_fdir(fid), fid)


def tem_fields(prefix):
    return sorted(k for k in load_manifest(_fdir(prefix)) if k.startswith(prefix))


def perturb(I, kind, level, rng):
    if kind in ("", "none", None):
        return I
    if kind == "blur":            # detector MTF: Gaussian PSF, sigma = level px
        return ndimage.gaussian_filter(I, level, mode="reflect")
    if kind == "drift":           # linear drift of length `level` px during the exposure, random direction
        a = rng.uniform(0, np.pi)
        n = max(int(np.ceil(level * 4)), 2)
        acc = np.zeros_like(I)
        for t in np.linspace(-level / 2, level / 2, n):
            acc += ndimage.shift(I, (t * np.sin(a), t * np.cos(a)), order=3, mode="reflect")
        return acc / n
    if kind == "rotate":          # image rotation by `level` degrees (CTF axis rotates with it)
        return ndimage.rotate(I, level, reshape=False, order=3, mode="reflect")
    if kind == "scale":           # pixel-size calibration error: true pixel = nominal * (1 + level)
        z = 1.0 + level
        c = (np.array(I.shape) - 1) / 2
        return ndimage.affine_transform(I, np.eye(2) / z, offset=c - c / z, order=3, mode="reflect")
    if kind == "contamination":   # smooth additive background, `level` x mean, random low-order pattern
        yy, xx = np.mgrid[0:I.shape[0], 0:I.shape[1]] / I.shape[0]
        g = sum(rng.normal() * np.cos(2 * np.pi * (fx * xx + fy * yy) + rng.uniform(0, 6.3))
                for fx, fy in [(0.5, 0.2), (0.3, 1.0), (1.2, 0.4)])
        g = (g - g.min()) / (np.ptp(g) + 1e-12)
        return I + level * I.mean() * g
    if kind == "readout":
        return I
    raise ValueError(kind)


def render(row):
    rng = np.random.default_rng(int(row["seed"]))
    F = field(row["field"])
    kind = row.get("perturb", "")
    if kind == "shift":         # V3: rigid lateral offset of the specimen by `level` px (a different stage position)
        t = rng.uniform(0, 2 * np.pi)
        L = float(row["level"]) * F.dx
        from .physics import polar_to_cart
        I = F.image(float(row["defocus_nm"]), *polar_to_cart(float(row["astigmatism_nm"]), float(row["astigmatism_deg"])),
                    L * np.cos(t), L * np.sin(t))
    elif kind == "noise":       # V3 control: no specimen contrast at all (flat illumination + Poisson noise)
        I = np.ones((F.c, F.c))
    else:
        I = F.image_polar(float(row["defocus_nm"]), float(row["astigmatism_nm"]), float(row["astigmatism_deg"]))
        I = perturb(I, kind, float(row.get("level") or 0), rng)
    if row["dose"] in ("noise-free", "nf"):
        return I.astype(np.float32)
    lam = np.maximum(I / I.mean() * float(row["dose"]), 0)
    y = rng.poisson(lam).astype(np.float32)
    if row.get("perturb") == "readout":
        y = y + rng.normal(0, float(row["level"]), y.shape).astype(np.float32)
    return y


def write(name, rows):
    DS.mkdir(parents=True, exist_ok=True)
    keys = ["case", "field", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "dose", "seed", "perturb", "level", "group"]
    with open(DS / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    return DS / f"{name}.csv"


def read(name):
    return list(csv.DictReader(open(DS / f"{name}.csv")))
