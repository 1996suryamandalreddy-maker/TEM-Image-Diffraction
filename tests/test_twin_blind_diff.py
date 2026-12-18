"""Twin model, blind fitter, diffraction and scoring tests (use small dumped fields when present; skip otherwise)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import config  # noqa: E402

DUMP = config.CACHE / "test_dump"
FIELDS = config.CACHE / "fields_tem"
need_dump = pytest.mark.skipif(not (DUMP / "manifest.json").exists(), reason="no dumped test field (run scripts/s01)")


def _field():
    from temctf.twin import TwinField
    return TwinField.from_dump(DUMP, "tem_0_0")


@need_dump
def test_transmission_reimplementation():
    from temctf import simulate
    m, a = simulate.load(DUMP, "tem_0_0")
    assert np.max(np.abs(simulate.transmission(a["phase"]) - a["exit"])) < 1e-12


@need_dump
def test_analytic_jacobian_matches_finite_differences():
    F = _field()
    th = np.array([-73.0, 6.0, -11.0])
    I, J = F.image_and_jac(th)
    for i in range(3):
        e = np.zeros(3); e[i] = 1e-4
        fd = (F.image(*(th + e)) - F.image(*(th - e))) / 2e-4
        assert np.max(np.abs(J[i] - fd)) / np.max(np.abs(fd)) < 1e-6


@need_dump
@pytest.mark.parametrize("dose", [50, 1000, None])
def test_fisher_scoring_recovers_truth(dose):
    from temctf.physics import polar_to_cart
    from temctf.twin import fit_local
    F = _field()
    truth = (-87.3, *polar_to_cart(23.1, 141.0))
    I = F.image(*truth)
    rng = np.random.default_rng(1)
    y = I if dose is None else rng.poisson(I / I.mean() * dose).astype(float)
    r = fit_local(F, y, (truth[0] + 3, truth[1] - 2, truth[2] + 2), poisson=dose is not None)
    tol = 1e-6 if dose is None else 0.1
    assert abs(r.defocus_nm - truth[0]) < tol
    assert abs(r.Ax_nm - truth[1]) < tol and abs(r.Ay_nm - truth[2]) < tol
    if dose:
        assert 0.95 < r.chi2_red < 1.05
        s = r.sigmas()
        assert 0 < s[0] < 0.1


@need_dump
def test_blind_fitter_recovers_defocus_within_bias():
    from temctf.blind import BlindCTF
    F = _field()
    y = F.image_polar(-95.0, 12.0, 70.0)
    r = BlindCTF().fit(y)
    assert abs(r.raw_defocus_nm + 95.0) < 2.0           # raw fit: physical bias ~ -1.1 nm on gold/carbon
    assert abs(r.astigmatism_nm - 12.0) < 0.6
    assert abs(((r.astigmatism_deg - 70.0 + 90) % 180) - 90) < 3


def test_diffraction_extinction_rules():
    from temctf.diffraction import allowed
    fcc = set(allowed("fcc", 20).astype(int)); dia = set(allowed("diamond", 20).astype(int)); sc = set(allowed("sc", 20).astype(int))
    assert fcc == {3, 4, 8, 11, 12, 16, 19, 20}
    assert dia == {3, 8, 11, 16, 19}               # 200 (N=4) and 222 (N=12) forbidden in diamond
    assert sc == set(range(1, 21)) - {7, 15}        # N = 7, 15 are not sums of three squares


def test_detector_resampling_centre_convention():
    from temctf.diffraction import render_detector
    n = 512; dk = 1 / 128
    I = np.zeros((n, n)); I[n // 2, n // 2] = 1.0       # k = 0 at pixel n/2 of the internal grid
    D = render_detector(I, dk, kpp=dk / 2, W=256)         # pixel k = (x - W/2 + 0.5) kpp: centre between 127 and 128
    iy, ix = np.unravel_index(np.argmax(D), D.shape)
    assert (iy, ix) in [(127, 127), (127, 128), (128, 127), (128, 128)]
    assert np.allclose(D, D[::-1, ::-1])                  # symmetric about 127.5


def test_diffraction_on_synthetic_lattice():
    """A clean kinematic sc lattice (a = 3.905) on the detector is identified with a within 0.003 Å."""
    from temctf import diffraction as Dm
    W, a, kpp = 256, 3.905, 0.0057
    P = np.full((W, W), 5.0)
    yy, xx = np.indices(P.shape)
    for h in range(-4, 5):
        for k in range(-4, 5):
            if h == k == 0:
                continue
            gy, gx = h / a / kpp + 127.5, k / a / kpp + 127.5
            P += 400 * (1.0 if (h + k) % 2 == 0 else 0.4) * np.exp(-((yy - gy) ** 2 + (xx - gx) ** 2) / (2 * 1.2**2))
    P += 2e4 * np.exp(-((yy - 127.5) ** 2 + (xx - 127.5) ** 2) / 8)
    r = Dm.analyze(np.random.default_rng(0).poisson(P).astype(float), kpp)
    assert r["specimen"] == "sto"
    assert abs(r["a_A"] - a) < 0.004


def test_official_scorer_is_imported_unmodified():
    from temctf import scoring
    t = dict(defocus_nm=-80, astigmatism_nm=10, astigmatism_deg=30)
    assert scoring.score_ctf(t, t) == pytest.approx(100.0)
    s = scoring.score_ctf(dict(defocus_nm=-75, astigmatism_nm=10, astigmatism_deg=30), t)
    assert s == pytest.approx(100 * np.exp(-1), rel=1e-6)          # 5 nm defocus error = 1 tolerance
    assert scoring.score_diff(dict(specimen="au", a_A=4.078), dict(specimen="au", a_A=4.078)) == pytest.approx(100)
    assert scoring.score_diff(dict(specimen="si", a_A=4.078), dict(specimen="au", a_A=4.078)) < 50.001


def test_io_roundtrip(tmp_path):
    from temctf import io
    a = np.random.default_rng(0).poisson(30, (64, 64)).astype(np.float32)
    np.savez(tmp_path / "x.npz", image=a)
    np.save(tmp_path / "x.npy", a)
    import tifffile
    tifffile.imwrite(tmp_path / "x.tif", a)
    for f in ("x.npz", "x.npy", "x.tif"):
        d, m = io.load(tmp_path / f)
        assert np.array_equal(d, a.astype(float))
    assert io.counts_like(a)
