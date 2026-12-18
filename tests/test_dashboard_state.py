"""Dashboard regression (V3): results must disappear when the case, field, method or settings change.
Unit tests of dashboard/state.py plus an end-to-end Streamlit AppTest run (skipped if streamlit is not installed)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
import state as S  # noqa: E402


def test_state_keys():
    ss = {}
    k1 = S.key(src="case:ctf/ctf-000.npz", method="v2_blind", pixel=0.89)
    k2 = S.key(src="case:ctf/ctf-001.npz", method="v2_blind", pixel=0.89)
    S.put(ss, "blind", k1, {"defocus_nm": -80})
    assert S.get(ss, "blind", k1) == {"defocus_nm": -80}
    assert S.get(ss, "blind", k2) is None            # another case: the old result is not shown ...
    assert S.get(ss, "blind", k1) is None            # ... and has been deleted
    S.put(ss, "hyb", S.key(field="ch_0_0"), 1)
    assert S.get(ss, "hyb", S.key(field="nb_cal_20_0")) is None
    assert S.key(a=1, b=2) == S.key(b=2, a=1)


st_testing = pytest.importorskip("streamlit.testing.v1")


def _metrics(at):
    return [m.value for m in at.metric]


def test_app_switching_clears_results():
    at = st_testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value("ctf").run()               # part
    at.sidebar.selectbox[1].set_value("ctf-000").run()           # case
    at.button(key="btn_blind").click().run()
    assert not at.exception
    m0 = _metrics(at)
    assert m0 and any("." in str(v) for v in m0)                 # blind numbers shown for ctf-000
    at.sidebar.selectbox[1].set_value("ctf-001").run()           # switch case
    assert _metrics(at) == []                                    # old numbers gone
    # hybrid result tied to the field
    at.button(key="btn_hyb").click().run()
    assert not at.exception
    assert len(at.success) == 1
    field_box = [s for s in at.selectbox if s.label.startswith("Specimen field")][0]
    field_box.set_value(field_box.options[1]).run()              # another field
    assert len(at.success) == 0                                  # the hybrid result for ch_0_0 is gone
    # diffraction: weak pattern, then switch case and method
    at.sidebar.selectbox[0].set_value("diffraction").run()
    at.sidebar.selectbox[1].set_value("diff-015").run()
    at.button(key="btn_diff").click().run()
    assert not at.exception and _metrics(at)
    at.sidebar.selectbox[1].set_value("diff-016").run()
    assert _metrics(at) == []
    at.button(key="btn_diff").click().run()
    assert _metrics(at)
    radio = [r for r in at.radio if r.label == "Diffraction method"][0]
    radio.set_value("v2").run()
    assert _metrics(at) == []                                    # method changed -> result removed
