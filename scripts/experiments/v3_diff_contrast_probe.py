"""Diagnostic (uses labels, evaluation only): ring-relative contrast of detected spots ON vs OFF the true rings."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from temctf import diffbench3 as B, diff3, diffraction as D

R = B.rows('v3', 'cal')[::7]
on, off = [], []
for r in R:
    y, kpp = B.render(r)
    c = D.find_center(np.clip(y, 0, None)); sp = D.spots_v1(y, c, nmax=200)
    if not len(sp): continue
    con = diff3.ring_contrast(y, c, sp)
    g = np.hypot(sp[:, 0] - c[0], sp[:, 1] - c[1]) * kpp
    a = float(r['a_A']); gN = np.sqrt(D.NS_ALL[r['specimen']]) / a
    near = np.min(np.abs(g[:, None] / gN[None] - 1), 1) < 0.006
    on += list(con[near]); off += list(con[~near])
on, off = np.array(on), np.array(off)
for t in (2, 3, 4, 6, 8, 12, 20):
    print(f"contrast>{t}: on-ring {np.mean(on > t):.2f} ({np.sum(on > t)})  off-ring {np.mean(off > t):.3f} ({np.sum(off > t)})")
