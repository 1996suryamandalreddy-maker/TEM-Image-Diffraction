"""Prediction-file validation (scripts/s10_challenge_predict.py): schema, ids, classes, units, blanks, angles."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("s10", Path(__file__).resolve().parents[1] / "scripts" / "s10_challenge_predict.py")
s10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s10)

CS = [dict(case=f"ctf-{i:03d}", part="ctf") for i in range(60)] + [dict(case=f"diff-{i:03d}", part="diffraction") for i in range(32)]


def good():
    rows = []
    for c in CS:
        if c["part"] == "ctf":
            rows.append(dict(case=c["case"], defocus_nm="-80.1", astigmatism_nm="12.3", astigmatism_deg="45.0", specimen="", a_A=""))
        else:
            rows.append(dict(case=c["case"], defocus_nm="", astigmatism_nm="", astigmatism_deg="", specimen="au", a_A="4.078"))
    return rows


def test_good_passes():
    assert s10.validate(good(), CS)


@pytest.mark.parametrize("mut", [
    lambda R: R.pop(),                                                     # missing id
    lambda R: R.append(dict(R[0])),                                        # duplicate
    lambda R: R[70].update(specimen="gold"),                               # bad class
    lambda R: R[70].update(a_A="0.4078"),                                  # nm instead of Å
    lambda R: R[3].update(defocus_nm="nan"),                               # not finite
    lambda R: R[3].update(astigmatism_deg="180.0"),                        # angle range
    lambda R: R[3].update(specimen="au"),                                  # CTF row with a specimen
    lambda R: R[70].update(defocus_nm="-50"),                              # diffraction row with CTF values
    lambda R: R[3].update(defocus_nm="-80000"),                            # Å or pm instead of nm
])
def test_bad_fails(mut):
    R = good(); mut(R)
    with pytest.raises(s10.ValidationError):
        s10.validate(R, CS)


def test_angle_wrap_after_rounding():
    assert s10.wrap_angle(179.99996) == 0.0
    assert s10.wrap_angle(-10) == 170.0
    assert 0 <= s10.wrap_angle(359.9999) < 180
