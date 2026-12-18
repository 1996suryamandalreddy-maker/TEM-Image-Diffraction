"""Phase 3a: physical origin of the blind defocus bias. Noise-free images, uncalibrated V2 blind fitter.

Objects (built from the simulator's projected phase maps of CAL fields, with TEM-view's exact transmission function):
  weak_random     exp(i 0.05 g), g Gaussian random field (control: an ideal weak-phase object)
  temview         TEM-view gold on carbon (the challenge's specimen type)
  phase_only      TEM-view phase, |exit| = 1 (no amplitude contrast)
  no_saturation   phase not tanh-saturated (raw - mean), with TEM-view absorption
  linearised      TEM-view phase x 0.1, amplitude 1 (weak-phase limit of the real potential)
  carbon_only     gold particles removed from the potential (replaced by carbon texture from a gold-free field)
  gold_only       carbon removed (gold particles on vacuum)
  strong_amp      TEM-view with 5x the absorption coefficient
  thickness t=5/30/50 nm, apoferritin in ice, graphene (simulator fields)
Every object is imaged at the same 24 (df, A, axis) settings; the defocus error statistics form the table.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, simulate
from temctf.datasets import FIELDS_TEM, tem_fields

OUT = config.RESULTS / "bias_physics"


def objects(fid):
    m, a = simulate.load(FIELDS_TEM, fid)
    ph = a["phase"]
    c = 0.0032
    raw = ph * c
    mean = raw.mean()
    rng = np.random.default_rng(abs(hash(fid)) % 2**32)
    from scipy.ndimage import gaussian_filter, binary_dilation
    g = gaussian_filter(rng.normal(size=ph.shape), 0.7, mode="wrap"); g /= g.std()
    sm = gaussian_filter(raw, 3)
    gold = binary_dilation(sm > np.median(sm) + 0.15, iterations=3)
    carbon = raw.copy()
    donor = simulate.load(FIELDS_TEM, "au_val_00")[1]["phase"] * c   # carbon-only simulator field (no gold anywhere)
    carbon[gold] = donor[gold] - donor.mean() + raw[~gold].mean()
    goldonly = np.where(gold, raw, mean)
    def tv(r, sat=True, amp_k=0.04):
        mm = r.mean()
        p = 1.25 * np.tanh((r - mm) / 1.25) if sat else (r - mm)
        return np.exp(-amp_k * np.maximum(0, r - mm)) * np.exp(1j * p)
    return m, {"weak_random": np.exp(1j * 0.05 * g), "temview": a["exit"], "phase_only": np.exp(1j * np.angle(a["exit"])),
               "no_saturation": tv(raw, sat=False), "linearised": np.exp(1j * 0.1 * (raw - mean)), "carbon_only": tv(carbon),
               "gold_only": tv(goldonly), "strong_amp": tv(raw, amp_k=0.2)}, float(gold.mean())


SETTINGS = [(df, A, ang) for df in (-140, -110, -80, -55, -35, -22) for A, ang in ((2, 30), (12, 100), (25, 160), (38, 70))]


def run_object(args):
    import os
    os.environ["OMP_NUM_THREADS"] = "2"
    import scipy.fft
    scipy.fft.set_workers(2)
    from temctf.blind import BlindCTF
    from temctf.twin import TwinField
    name, meta, exit_wave = args
    F = TwinField(exit_wave, meta)
    B = BlindCTF()
    errs = []
    for df, A, ang in SETTINGS:
        r = B.fit(F.image_polar(df, A, ang))
        errs.append((df, A, r.raw_defocus_nm - df, r.astigmatism_nm - A))
    return name, errs


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    gold_frac = []
    for fid in tem_fields("nb_cal_")[:2] + tem_fields("xyzg_cal_")[:2]:
        m, objs, gf = objects(fid)
        gold_frac.append(gf)
        jobs += [(f"{k}|{fid}", m, v) for k, v in objs.items()]
    for prefix, label in [("au_cal_", "carbon only (simulator)"), ("au_t5_", "carbon 5 nm"), ("au_t30_", "carbon 30 nm"), ("au_t50_", "carbon 50 nm"),
                          ("xyzv_dense_", "gold dense small"), ("xyzv_large_", "gold few large"),
                          ("apo_", "apoferritin in ice"), ("gr_", "graphene")]:
        for fid in tem_fields(prefix)[:3]:
            m, a = simulate.load(FIELDS_TEM, fid)
            jobs.append((f"{label}|{fid}", m, a["exit"]))
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(run_object, jobs))
    table = {}
    for name, errs in res:
        obj = name.split("|")[0]
        table.setdefault(obj, []).extend(errs)
    summ = {}
    for obj, e in table.items():
        e = np.array(e)
        lo = e[:, 0] <= -80
        summ[obj] = dict(n=len(e), df_bias=round(float(e[:, 2].mean()), 3), df_sd=round(float(e[:, 2].std()), 3),
                         df_bias_strong_uf=round(float(e[lo, 2].mean()), 3), df_bias_weak_uf=round(float(e[~lo, 2].mean()), 3),
                         A_bias=round(float(e[:, 3].mean()), 3), A_sd=round(float(e[:, 3].std()), 3))
        print(f"{obj:22s}", summ[obj])
    json.dump({"summary": summ, "gold_area_fraction": gold_frac, "raw": {k: np.array(v).tolist() for k, v in table.items()}},
              open(OUT / "bias_physics.json", "w"), indent=1)
