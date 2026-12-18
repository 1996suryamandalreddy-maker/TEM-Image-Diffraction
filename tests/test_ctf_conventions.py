"""CTF conventions end to end (V3): units, defocus sign, two-fold astigmatism axis, angle wrapping, near-zero
astigmatism, noise model and dose, blur / drift transfer, registration. Uses a stored simulator field (validation split)."""
import numpy as np
import pytest

from temctf import datasets, physics, twin
from temctf.blind import BlindCTF
from temctf.physics import angle_diff_deg, polar_to_cart

FID = "xyzg_val_0"
pytestmark = pytest.mark.skipif(not (datasets.FIELDS_TEM / f"{FID}.bin").exists(), reason="field dump missing")


@pytest.fixture(scope="module")
def F():
    f = datasets.field(FID)
    f.set_mtf(0, 0, 0)
    return f


@pytest.fixture(scope="module")
def B():
    return BlindCTF()


def test_units_pixel_and_wavelength(F):
    assert F.dx == pytest.approx(0.892857, rel=1e-5)          # Å per pixel (cases.csv pixel_A)
    assert F.lam == pytest.approx(physics.wavelength_A(200), rel=1e-9)
    assert F.Cs == pytest.approx(1.2e7, rel=1e-9)             # Cs in Å (1.2 mm)


@pytest.mark.parametrize("df", [-80.0, -30.0, 40.0])
def test_defocus_sign(F, B, df):
    """Negative = underfocus (challenge README). Overfocus must come back positive, not mirrored."""
    r = B.fit(F.image(df, *polar_to_cart(6.0, 30.0)) * 1.0)
    assert np.sign(r.raw_defocus_nm) == np.sign(df)
    assert abs(r.raw_defocus_nm - df) < 3.0


@pytest.mark.parametrize("ang", [10.0, 95.0, 170.0])
def test_astigmatism_axis_and_wrap(F, B, ang):
    r = B.fit(F.image(-90.0, *polar_to_cart(15.0, ang)))
    assert 0 <= r.astigmatism_deg < 180
    assert abs(angle_diff_deg(r.astigmatism_deg, ang)) < 3.0
    # an axis of ang + 180 is the same astigmatism
    assert np.allclose(F.image(-90.0, *polar_to_cart(15.0, ang)), F.image(-90.0, *polar_to_cart(15.0, ang + 180)))


def test_near_zero_astigmatism(F, B):
    """A1 = 0: the magnitude must be small; the axis is undefined and the official score ignores it below 3 nm."""
    r = B.fit(F.image(-70.0, 0.0, 0.0))
    assert r.astigmatism_nm < 1.0
    from temctf.scoring import official
    s0 = official.case_score(dict(defocus_nm="-70", astigmatism_nm=str(r.astigmatism_nm), astigmatism_deg="0"),
                             dict(defocus_nm="-70", astigmatism_nm="0", astigmatism_deg="123"))
    assert s0 > 95


def test_noise_model_poisson_and_dose(F):
    row = dict(field=FID, defocus_nm=-80, astigmatism_nm=5, astigmatism_deg=20, dose="200", seed=7)
    y = datasets.render(row)
    I = F.image_polar(-80, 5, 20)
    lam = I / I.mean() * 200
    assert y.mean() == pytest.approx(200, rel=0.01)          # the dose (counts / px) is the image mean
    z2 = ((y - lam) ** 2 / lam).mean()
    assert z2 == pytest.approx(1.0, abs=0.03)                 # Poisson: variance = mean


def test_twin_recovers_optics_noise_free(F):
    y = F.image(-63.0, *polar_to_cart(12.0, 140.0))
    r = twin.fit_local(F, y, (-61.0, *polar_to_cart(10.0, 135.0)), poisson=False)
    assert abs(r.defocus_nm + 63) < 0.01 and abs(r.astigmatism_nm - 12) < 0.01
    assert abs(angle_diff_deg(r.astigmatism_deg, 140)) < 0.05


def test_mtf_identity_and_registration(F):
    a = F.image(-80, 3, 2)
    F.set_mtf(0, 0, 0)
    assert np.array_equal(a, F.image(-80, 3, 2))
    F.set_mtf(1.0, 3.0, 40.0)
    b = F.image(-80, 3, 2)
    F.set_mtf(0, 0, 0)
    assert b.std() < a.std()                                    # blur lowers contrast
    y = F.image(-80, 3, 2, tx=5 * F.dx, ty=-3 * F.dx)
    sim, (tx, ty), _ = twin.registered_image(F, y, -80, 3, 2)
    assert tx == pytest.approx(5 * F.dx, abs=0.1) and ty == pytest.approx(-3 * F.dx, abs=0.1)


def test_blur_search_finds_drift(F):
    rng = np.random.default_rng(3)
    F.set_mtf(0.0, 4.0, 60.0)
    I = F.image(-80, *polar_to_cart(8, 30))
    F.set_mtf(0, 0, 0)
    y = rng.poisson(I / I.mean() * 1000).astype(float)
    sg, d, ang, _ = twin.search_blur(F, y, np.array([-80, *polar_to_cart(8, 30)]), poisson=True)
    assert d == pytest.approx(4.0, abs=1.01) and abs(angle_diff_deg(ang, 60)) <= 15
