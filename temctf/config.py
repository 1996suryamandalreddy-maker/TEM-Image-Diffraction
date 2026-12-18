"""Public release. Run prepare.py to fetch pinned inputs and simulate fields.
    TEMCTF_KIT       folder holding challenges/03-analysis-ground-truth (cases.csv, data/, score_analysis.py)
    TEMCTF_TEMVIEW   TEM-view checkout (only js/ is used; needed only to dump NEW simulator fields)
    TEMCTF_NODE      node.exe (only needed to dump NEW simulator fields)
    TEMCTF_V1        V1 folder, ONLY for optional V1 / reference comparisons (never used for predictions)
    TEMCTF_WORKERS   default worker-process count for parallel runs

Prediction needs: the kit, data/fields_tem/ch_0_0.* (challenge-field dump, for the twin) and
results/calibration/*.json. Simulator + Node generate fields (scripts/s01, s04, v3_*).
"""
import os
import shutil
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
V2 = V3                      # historical name used across modules: "this installation's root"
ROOT = V3


def _env_path(name, default):
    v = os.environ.get(name)
    return Path(v) if v else default


TEMVIEW = _env_path("TEMCTF_TEMVIEW", V3 / "external/TEM-view")
KIT = _env_path("TEMCTF_KIT", V3 / "external/kit")
CHALLENGE = KIT / "challenges/03-analysis-ground-truth"
DATA = CHALLENGE / "data"
CASES_CSV = DATA / "cases.csv"


def _node():
    if os.environ.get("TEMCTF_NODE"):
        return Path(os.environ["TEMCTF_NODE"])
    local = V3 / "external/node/node.exe"
    if local.exists():
        return local
    w = shutil.which("node")
    return Path(w) if w else local


NODE = _node()
# Optional, comparison only. Never read by the prediction path (tests/test_reproducibility.py checks this).
V1 = _env_path("TEMCTF_V1", V3 / "archive/v1")

RESULTS = V3 / "results"
FIG = V3 / "figures"
CACHE = V3 / "data"          # generated simulator dumps and validation sets
SUB = V3 / "local_predictions"   # local prediction CSVs and per-case reports (not a submission)
WORKERS = int(os.environ.get("TEMCTF_WORKERS", max(1, (os.cpu_count() or 2) - 2)))

# Challenge conditions (cases.csv; TEM-view generic200 profile, corrector off)
KV = 200.0
CS_MM = 1.2
PIXEL_A = 0.892857
SPECIMENS = ("au", "si", "sto")
A_LIT = {"au": 4.078, "si": 5.431, "sto": 3.905}   # Å, literature / TEM-view values; used only as search priors

SEED = 20261216


def require(path, what):
    """Raise a clear error naming the missing resource and how to provide it."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{what} not found at {p}. See README 'Paths and external resources' "
                                f"(set the matching TEMCTF_* environment variable or re-run setup_windows.ps1).")
    return p
