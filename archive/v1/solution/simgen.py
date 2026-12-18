"""Headless TEM-view helper: generate labelled CTF / diffraction cases like the challenge's."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TEMVIEW_ROOT", str(ROOT.parents[1] / "external/TEM-view"))
# Node is resolved via PATH.
os.environ["PYTHONUTF8"] = "1"
sys.path.insert(0, str(ROOT.parents[1] / "external/kit" / "kit"))
import temview_kit as tk  # noqa
import numpy as np  # noqa

_tem = None
def tem():
    global _tem
    if _tem is None:
        _tem = tk.connect()
    return _tem
