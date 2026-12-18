"""V3 CTF reliability flag: rule behaviour and agreement with the recorded selection."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import config
from temctf.post import reliability as R


def test_twin_route_is_reliable():
    assert R.ctf_reliable({"selected": "twin", "blind_margin": 0.001, "sigma_df": 9})[0]


def test_ambiguous_ring_order_is_unreliable():
    ok, why = R.ctf_reliable({"selected": "blind", "blind_margin": 0.03, "sigma_df": 0.1})
    assert not ok and "ring order" in why


def test_broad_defocus_uncertainty_is_unreliable():
    ok, why = R.ctf_reliable({"margin": "inf", "sigma_df": "0.45"})       # blind-method CSV row (strings)
    assert not ok and "uncertainty" in why


def test_clean_blind_fit_is_reliable():
    assert R.ctf_reliable({"margin": math.inf, "sigma_df": 0.12})[0]
    assert not R.ctf_reliable({"margin": math.inf, "sigma_df": ""})[0]     # missing sigma is never "reliable"


def test_apply_never_changes_estimates():
    row = {"selected": "blind", "blind_margin": 0.5, "sigma_df": 0.2, "defocus_nm": -50.0, "astigmatism_nm": 3.0}
    before = dict(row)
    R.apply(row)
    assert all(row[k] == v for k, v in before.items()) and set(row) - set(before) == {"reliable", "reliable_reason"}


def test_constants_match_recorded_selection():
    p = config.RESULTS / "v3/ctf/reliability_selection.json"
    if p.exists():
        ch = json.loads(p.read_text())["chosen"]
        assert (ch["margin_min"], ch["sigma_df_max_nm"]) == (R.MARGIN_MIN, R.SIGMA_DF_MAX_NM)
