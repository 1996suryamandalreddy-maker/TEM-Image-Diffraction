"""Batch lattice prior: shrinks weak measurements in a room-temperature batch, leaves off-curve batches alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf.diffprior import A0, a_range, pool


def test_physical_range_gold():
    lo, hi = a_range("au")
    assert abs(lo - 4.078 * (1 + 1.42e-5 * (4.2 - 293))) < 1e-9 and abs(hi - 4.078 * (1 + 1.42e-5 * 1180)) < 1e-9


def test_room_batch_shrinks_weak_case():
    rng = np.random.default_rng(0)
    cases = [dict(specimen=s, a_A=A0[s] + rng.normal(0, 0.001), sigma_a=0.001) for s in ["sto", "au", "si"] * 10]
    cases.append(dict(specimen="au", a_A=4.098, sigma_a=0.02))          # weak, 0.02 A off
    out, w = pool(cases)
    assert w["room"] > 0.8
    assert abs(out[-1]["a_eb"] - 4.078) < 0.003


def test_offcurve_batch_not_pulled():
    rng = np.random.default_rng(1)
    cases = [dict(specimen=s, a_A=A0[s] * (1 + rng.uniform(-0.025, 0.025)), sigma_a=0.001) for s in ["sto", "au", "si"] * 10]
    out, w = pool(cases)
    assert w["free"] > 0.7
    err = [abs(o["a_eb"] - c["a_A"]) for o, c in zip(out, cases)]
    assert max(err) < 0.003


def test_confident_heated_measurement_kept():
    cases = [dict(specimen="sto", a_A=3.905 * (1 + 1.1e-5 * 707), sigma_a=0.0008) for _ in range(20)]
    out, w = pool(cases)
    assert w["thermal"] > 0.8 and abs(out[0]["a_eb"] - cases[0]["a_A"]) < 0.002
