import sys, csv; sys.path.insert(0, 'solution')
import numpy as np
from blind_diff import analyze
D = '../../external/kit/challenges/03-analysis-ground-truth/data/'
T = {r['case']: r for r in csv.DictReader(open('runs/twin_diff.csv'))}
A0 = {'au': 4.078, 'si': 5.431, 'sto': 3.905}
sc, rows = [], []
for c in csv.DictReader(open(D + 'cases.csv')):
    if c['part'] != 'diffraction': continue
    p = np.load(D + c['file'])['pattern']; r = analyze(p, float(c['k_per_px_invA']))
    t = T[c['case']]['specimen']
    s = (r['specimen'] == t) * (50 + 50 * np.exp(-((r['a_A'] - A0[t]) / 0.02) ** 2)) if np.isfinite(r['a_A']) else 50 * (r['specimen'] == t)
    sc.append(s); rows.append(dict(case=c['case'], dose=c['counts_per_px'], L=c['camera_length_mm'], ref_specimen=t, **r, score=round(float(s), 1)))
    print(c['case'], c['counts_per_px'], c['camera_length_mm'], 'ref', t, {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}, round(float(s), 1))
print('mean score', np.mean(sc))
with open('runs/blind_diff.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
