"""Check sign conventions: twin translation (tx, ty) vs phase_correlation_shift, and MTF Jacobian by finite differences."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from temctf import datasets, twin
F = datasets.field("xyzg_val_0")
a = F.image(-80, 5, 3)
b = F.image(-80, 5, 3, tx=2 * F.dx, ty=-1 * F.dx)
print("phase_correlation_shift(sim, shifted) rows, cols:", twin.phase_correlation_shift(a, b)[:2], "(tx=+2 px, ty=-1 px)")
F.set_mtf(1.0, 3.0, 30.0)
th = np.array([-80.0, 5.0, 3.0])
I, J = F.image_and_jac(th)
h = 1e-3
for i in range(3):
    e = np.zeros(3); e[i] = h
    fd = (F.image_and_jac(th + e)[0] - F.image_and_jac(th - e)[0]) / (2 * h)
    print("param", i, "rel jac err", float(np.abs(fd - J[i]).max() / np.abs(J[i]).max()))
