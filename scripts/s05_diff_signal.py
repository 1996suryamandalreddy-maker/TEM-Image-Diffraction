"""Per-field crystalline signal strength (uses the validation LABELS - for evaluation only, never by the analysers).
Bragg contrast C = max over the true allowed rings (|k| < 0.9 1/A) of I / (azimuthal median of I at that radius), on the
noise-free internal intensity. Carbon speckle alone gives C ~ 10-30; fields below C_MIN have no identifiable crystal."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import numpy as np
from temctf import config, simulate, diffraction as D
from temctf.datasets import DS, FIELDS_DIFF

rows = list(csv.DictReader(open(DS / "diff.csv")))
truth = {r["field"]: (r["specimen"], float(r["a_A"])) for r in rows}
carbon_ref = []
out = {}
for f, (sp, a) in truth.items():
    m, d = simulate.load(FIELDS_DIFF, f)
    I = d["I"]; n = I.shape[0]; dk = m["dk"]
    yy, xx = np.indices(I.shape) - n // 2
    k = np.hypot(yy, xx) * dk
    kb = np.round(k / dk).astype(int)
    med = np.array([np.median(I[kb == i]) if (kb == i).any() else np.nan for i in range(kb.max() + 1)])
    ratio = I / med[kb]
    C = 0.0
    for N in D.NS_ALL[sp]:
        g = np.sqrt(N) / a
        if g > 0.9:
            break
        ring = np.abs(k - g) < 1.5 * dk
        C = max(C, float(ratio[ring].max()))
    # same statistic at radii that are NOT reflections of any candidate: the speckle reference
    ref = 0.0
    for g in (0.3, 0.55, 0.75):
        ring = np.abs(k - g) < 1.5 * dk
        ref = max(ref, float(ratio[ring].max()))
    out[f] = dict(C=round(C, 1), speckle_ref=round(ref, 1), C_over_ref=round(C / ref, 2))
json.dump(out, open(config.RESULTS / "diff_field_signal.json", "w"), indent=1)
for f, v in sorted(out.items(), key=lambda x: x[1]["C_over_ref"])[:20]:
    print(f, v)
