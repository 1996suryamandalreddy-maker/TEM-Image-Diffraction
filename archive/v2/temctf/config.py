import os
import shutil
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
V1 = V2.parent / "v1"


def _first(*cands):
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return Path(cands[-1]) if cands[-1] else None


EXT = V2.parents[1] / "external"
TEMVIEW = _first(os.environ.get("TEMCTF_TEMVIEW"), EXT / "TEM-view")
KIT = _first(os.environ.get("TEMCTF_KIT"), EXT / "kit")
CHALLENGE = KIT / "challenges/03-analysis-ground-truth"
DATA = CHALLENGE / "data"
CASES_CSV = DATA / "cases.csv"
NODE = _first(os.environ.get("TEMCTF_NODE"), shutil.which("node") or "node")
RESULTS = V2 / "results"
FIG = V2 / "figures"
CACHE = V2 / "data"          # generated simulator dumps and validation sets
SUB = V2 / "submissions"

# Challenge conditions (cases.csv; TEM-view generic200 profile, corrector off)
KV = 200.0
CS_MM = 1.2
PIXEL_A = 0.892857
SPECIMENS = ("au", "si", "sto")
A_LIT = {"au": 4.078, "si": 5.431, "sto": 3.905}   # Å, literature / TEM-view values; used only as search priors

SEED = 20261216
