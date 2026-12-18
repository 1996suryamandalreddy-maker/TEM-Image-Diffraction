"""Experiment: gold lattice parameter from the ring profile vs. from spots, on the CAL split (by signal and #spots)."""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from temctf import config

D = {r['case']: r for r in csv.DictReader(open(config.CACHE / 'datasets/diff.csv'))}

def go(case):
    from temctf import diffbench, diffraction as Dm
    row = D[case]; y, kpp = diffbench.render(row)
    c = Dm.find_center(y)
    a, s = Dm.profile_fit_a(y, c, kpp, 'au', 4.078)
    return case, a, s

if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "cal"
    sig = json.load(open(config.RESULTS / 'diff_field_signal.json'))
    R = [r for r in csv.DictReader(open(config.RESULTS / f'bench/v2_blind__diff_{split}.csv')) if r['specimen'] == 'au' and r['pred_specimen'] == 'au']
    with ProcessPoolExecutor(14) as ex:
        out = list(ex.map(go, [r['case'] for r in R], chunksize=4))
    P = {c: (a, s) for c, a, s in out}
    for strong in (True, False):
        for few in (True, False):
            S = [r for r in R if ((sig[r['field']]['C_over_ref'] >= 2.5) == strong) and ((int(r['pred_n_v1ls']) < 5) == few)]
            if not S: continue
            e1 = np.array([float(r['pred_a_A']) - float(r['a_A']) for r in S]); e2 = np.array([P[r['case']][0] - float(r['a_A']) for r in S])
            print('strong' if strong else 'weak', 'few spots' if few else 'many', len(S),
                  'spot: med|e| %.4f bias %.4f p90 %.4f | profile: med|e| %.4f bias %.4f p90 %.4f' % (
                      np.median(abs(e1)), np.median(e1), np.percentile(abs(e1), 90), np.nanmedian(abs(e2)), np.nanmedian(e2), np.nanpercentile(abs(e2), 90)))
    json.dump(P, open(config.RESULTS / f'bench/au_profile_{split}.json', 'w'))
