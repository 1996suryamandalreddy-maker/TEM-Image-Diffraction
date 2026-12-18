import sys; sys.path.insert(0, 'solution')
import numpy as np, csv
from scipy.optimize import minimize
from blind_ctf import BlindCTF
V = 'runs/val/'; T = {r['case']: r for r in csv.DictReader(open(V + 'truth.csv'))}
cases = list(csv.DictReader(open(V + 'cases.csv')))[90::3]
def probe(label, imgs=None, **kw):
    B = BlindCTF(**kw); errs = []
    for i, c in enumerate(cases):
        y = np.load(V + c['file'])['image'] if imgs is None else imgs[i]
        t = T[c['case']]
        P = B.spectrum(y); b = B.radial_bg(P); w = 1 / b**2
        p0 = [float(t['defocus_nm']), float(t['astigmatism_nm']), float(t['astigmatism_deg'])]
        r = minimize(lambda p: B.profile_rss(P, w, p), p0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-10))
        errs.append(r.x[0] - p0[0])
    print(label, 'df bias %.3f +- %.3f' % (np.mean(errs), np.std(errs)), np.round(errs, 2), flush=True)
if __name__ == '__main__':
    probe('default')
    probe('knot .1', knot_step=0.1)
    probe('knot .03', knot_step=0.03)
    probe('tile 224', tile=224, stride=16)
    probe('tile 112', tile=112, stride=16)
    probe('kmax .4', kmax=0.4)
    probe('kmin .15', kmin=0.15)
