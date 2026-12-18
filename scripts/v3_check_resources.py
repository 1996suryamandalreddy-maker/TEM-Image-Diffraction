"""Check (and print) every resource the V3 prediction path and the optional regeneration need, with hashes.
Exit code 1 if something required for PREDICTIONS is missing; simulator / Node are reported but optional."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import config, provenance as pv

req = {"challenge cases.csv": config.CASES_CSV, "official scorer": config.CHALLENGE / "score_analysis.py",
       "challenge field dump (twin)": config.CACHE / "fields_tem/ch_0_0.bin", "TEM field manifest": config.CACHE / "fields_tem/manifest.json",
       "blind CTF calibration": config.RESULTS / "calibration/blind_calibration.json"}
req.update({f"null field {i}": config.CACHE / f"fields_tem/au_cal_{i:02d}.bin" for i in range(4)})
req["CTF method"] = config.RESULTS / "v3/ctf/frozen_choice.json"
req.update({"V3 diffraction calibration": config.RESULTS / "v3/diff/calibration.json", "V3 frozen diffraction choice": config.RESULTS / "v3/diff/frozen_choice.json"})
opt = {"TEM-view simulator js": config.TEMVIEW / "js/sim.js", "Node.js": config.NODE}
bad = []
for k, p in req.items():
    ok = Path(p).exists()
    print(f"[{'ok' if ok else 'MISSING'}] {k}: {p}")
    if not ok:
        bad.append(k)
for k, p in opt.items():
    print(f"[{'ok' if Path(p).exists() else 'absent (optional)'}] {k}: {p}")
prov = config.V3 / "external" / "PROVENANCE.json"
if prov.exists():
    P = json.load(open(prov))
    cur = pv.digest(pv.sha256_tree(config.DATA))
    print(f"[{'ok' if cur == P.get('challenge_data_digest') else 'CHANGED'}] challenge data digest {cur[:16]}")
    if cur != P.get("challenge_data_digest"):
        bad.append("challenge data differ from the recorded provenance")
n = sum(1 for _ in open(config.CASES_CSV)) - 1 if config.CASES_CSV.exists() else 0
print(f"cases: {n}")
if bad:
    print("missing / inconsistent:", bad)
    sys.exit(1)
