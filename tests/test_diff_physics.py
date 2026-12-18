"""Diffraction physics and V3 classifier on synthetic spot patterns with known truth (no simulator needed)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import config, diff3, diffraction as D, physics, stats

LAM = physics.wavelength_A(200.0)


def test_wavelength_and_camera_constant():
    assert abs(LAM - 0.02507942) < 2e-7                                  # Å at 200 kV (relativistic)
    rows = [r for r in csv.DictReader(open(config.CASES_CSV)) if r["part"] == "diffraction"]
    for r in rows:                                                       # kpp = 44 / (L lambda) / 256, 1/Å per px
        assert abs(44.0 / (float(r["camera_length_mm"]) * LAM) / 256 - float(r["k_per_px_invA"])) < 1e-7


def test_extinction_rules():
    au, si, sto = (set(D.NS_ALL[s].astype(int)) for s in ("au", "si", "sto"))
    assert {3, 4, 8, 11, 12, 16} <= au and not ({1, 2, 5, 6} & au)      # fcc: h,k,l unmixed
    assert {3, 8, 11, 16, 19} <= si and not ({1, 2, 4, 12} & si)       # diamond: also h+k+l = 4n+2 absent (200, 222)
    assert {1, 2, 3, 4, 5, 6} <= sto                                    # primitive cubic: everything
    t = diff3.ring_table("si", eps_dd=0.15)
    assert t[4][0] == pytest.approx(0.15 * t[8][0])                    # Si 200 kept only as weak double diffraction
    assert t[12][0] == pytest.approx(0.15 * t[8][0])                   # Si 222 likewise
    assert 2 not in diff3.ring_table("au") and 2 in diff3.ring_table("sto")   # 110: STO only


def test_worked_example_au220():
    kpp = 0.01142205                                                     # diff-001, L = 600 mm
    g = 60.65 * kpp
    assert 1 / g * np.sqrt(8) == pytest.approx(4.083, abs=1e-3)         # R -> g -> d -> a


def synth(sp, a, kpp, center=(127.5, 127.5), n_per_ring=3, rings=None, dose=200, seed=0, spot=30.0):
    """Spots (with Friedel partners) on the rings of `sp` at lattice a, smooth carbon background, Poisson noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((256, 256)).astype(float)
    r = np.hypot(yy - center[0], xx - center[1])
    bg = 1.0 / (1 + (r / 20) ** 2) + 0.05
    I = bg / bg.mean()
    Ns = rings or [N for N in D.NS_ALL[sp][:6]]
    for N in Ns:
        R = np.sqrt(N) / a / kpp
        if R > 120:
            continue
        for _ in range(n_per_ring):
            t = rng.uniform(0, np.pi)
            for s in (1, -1):
                y, x = center[0] + s * R * np.sin(t), center[1] + s * R * np.cos(t)
                I += spot * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.0 ** 2)) / (1 + R / 60)
    return rng.poisson(I / I.mean() * dose).astype(float)


@pytest.mark.parametrize("sp,a", [("au", 4.10), ("si", 5.45), ("sto", 3.93)])
def test_v3_identifies_synthetic(sp, a):
    kpp = 0.00456882
    P = synth(sp, a, kpp, center=(129.3, 125.6), seed=1)
    r = diff3.analyze(P, kpp, {"c0": 6.0}, {})
    assert r["material_source"] == "spots"
    assert r["specimen"] == sp
    assert abs(r["a_A"] - a) < 0.01
    assert abs(r["center_row"] - 129.3) < 0.6 and abs(r["center_col"] - 125.6) < 0.6
    assert r["crystal_lr"] > 2.0                                       # crystal explains the spots better than random positions


def test_au_not_sto_when_110_absent():
    """Gold rings only (111, 200, 220, 311) at a = 3.995, where gold's rings coincide with STO's at a ~ 3.995:
    without STO's own 110 / 100 rings the evidence must favour gold (the V2 failure mode)."""
    kpp = 44.0 / (1000 * LAM) / 256          # L = 1000 mm: rings N = 3, 4, 8, 11 at 63 ... 121 px (on the detector)
    P = synth("au", 3.995, kpp, rings=[3, 4, 8, 11], seed=3, spot=150.0)
    r = diff3.analyze(P, kpp, {"c0": 8.0}, {})
    assert r["n_obs"] >= 4 and r["material_source"] == "spots"     # decided by spots, not by a fallback or default
    assert r["specimen"] == "au", (r["logev_au"], r["logev_sto"])


def test_noise_only_is_not_good_quality():
    rng = np.random.default_rng(5)
    yy, xx = np.indices((256, 256)).astype(float)
    bg = 1.0 / (1 + (np.hypot(yy - 127.5, xx - 127.5) / 20) ** 2) + 0.05
    P = rng.poisson(bg / bg.mean() * 200).astype(float)
    r = diff3.analyze(P, 0.00456882, {"c0": 6.0}, {})
    assert r["quality"] != "good"


def test_stats_helpers():
    p = np.eye(3)[[0, 1, 2, 0]]
    assert stats.brier(p, [0, 1, 2, 0]) == 0.0
    rng = np.random.default_rng(0)
    L = rng.normal(0, 3, (4000, 3))
    T_true = 2.5
    Pt = np.exp(L / T_true); Pt /= Pt.sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=pp) for pp in Pt])
    T, _ = stats.fit_temperature(L, y)
    assert abs(T - T_true) / T_true < 0.15
    ci = stats.cluster_ci(np.r_[np.ones(50), np.zeros(50)], ["a"] * 50 + ["b"] * 50, n=300)
    assert ci["n_groups"] == 2 and ci["ci"][0] <= 0.5 <= ci["ci"][1]
    rel, ece = stats.reliability([0.95] * 100, [1] * 95 + [0] * 5)
    assert ece < 1e-9
