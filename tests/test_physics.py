"""Physics / numerics unit tests. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import physics  # noqa: E402
from temctf.physics import angle_diff_deg, cart_to_polar, polar_to_cart  # noqa: E402


def test_wavelength_200kV():
    # relativistic electron wavelength at 200 kV: 0.02508 Å (TEM-view uses 12.2643 / sqrt(V (1 + 0.978476e-6 V)))
    assert physics.wavelength_A(200) == pytest.approx(0.02507942208, rel=1e-9)
    assert physics.wavelength_A(300) == pytest.approx(0.019687, rel=1e-4)


def test_polar_cart_roundtrip_and_periodicity():
    rng = np.random.default_rng(0)
    for _ in range(200):
        A, t = rng.uniform(0, 50), rng.uniform(0, 180)
        A2, t2 = cart_to_polar(*polar_to_cart(A, t))
        assert A2 == pytest.approx(A, abs=1e-12)
        assert abs(angle_diff_deg(t2, t)) < 1e-9
    # an axis is defined mod 180 deg
    assert abs(angle_diff_deg(179.5, 0.5)) == pytest.approx(1.0)
    assert cart_to_polar(*polar_to_cart(5, 190))[1] == pytest.approx(10)


def test_chi_cartesian_equals_polar():
    lam = physics.wavelength_A(200)
    k = np.linspace(0.01, 0.6, 50); phi = np.linspace(0, 2 * np.pi, 50)
    K, PHI = np.meshgrid(k, phi)
    Ax, Ay = polar_to_cart(17.0, 33.0)
    c1 = physics.chi_cart(K**2, PHI, lam, -80.0, Ax, Ay, 1.2e7)
    c2 = physics.chi_polar(K**2, PHI, lam, -80.0, 17.0, 33.0, 1.2e7)
    assert np.allclose(c1, c2, atol=1e-10)


def test_scherzer_and_first_zero():
    lam = physics.wavelength_A(200)
    # first CTF zero of a pure defocus (no Cs) at chi = pi: k^2 = 1/(lam |df|)
    k0 = physics.first_zero_k(-100.0, Cs_mm=0.0, kV=200.0)
    assert k0 == pytest.approx(1 / np.sqrt(lam * 1000.0), rel=1e-3)
    assert physics.scherzer_defocus_nm(1.2, 200) == pytest.approx(-np.sqrt(4 / 3 * 1.2e7 * lam) / 10, rel=1e-9)   # Scherzer: -sqrt(4/3 Cs lam)
