"""V3 must not identify gold from weakness alone: with no spot above the speckle the answer comes from observed data
(radial profile) and is flagged, and it does not always return the same material."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import diff3


def test_flat_pattern_is_flagged_not_gold_by_default():
    rng = np.random.default_rng(11)
    yy, xx = np.indices((256, 256)).astype(float)
    bg = 1.0 / (1 + (np.hypot(yy - 127.5, xx - 127.5) / 20) ** 2) + 0.05
    P = rng.poisson(bg / bg.mean() * 50).astype(float)
    r = diff3.analyze(P, 0.00456882, {"c0": 8.0}, {})
    assert r["n_obs"] == 0 and r["quality"] == "none"
    assert "undetermined" in r["flag"]
    assert r["material_source"] != "spots"


def test_profile_fallback_follows_rings():
    """Faint continuous rings (no spots above 8x speckle): the material follows the ring radii, not a default."""
    yy, xx = np.indices((256, 256)).astype(float)
    r = np.hypot(yy - 127.5, xx - 127.5)
    kpp = 0.00456882
    rng = np.random.default_rng(3)
    out = {}
    for sp, a, Ns in (("si", 5.43, (3, 8, 11)), ("sto", 3.905, (1, 2, 3, 4))):
        I = 1.0 / (1 + (r / 20) ** 2) + 0.05
        for N in Ns:
            I = I + 0.02 * np.exp(-(r - np.sqrt(N) / a / kpp) ** 2 / 2.0)
        P = rng.poisson(I / I.mean() * 1000).astype(float)
        out[sp] = diff3.analyze(P, kpp, {"c0": 50.0, "c0_fallback": 0.0}, {})["specimen"]
    assert out == {"si": "si", "sto": "sto"}, out
