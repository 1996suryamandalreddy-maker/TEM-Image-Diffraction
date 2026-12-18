"""Global twin search (no initial estimate): coarse grid of low-passed normalised cross-correlation, then Fisher
scoring from the best distinct candidates. Coarser than V1's grid (V1: 2 nm x 4 nm x 10 deg + Nelder-Mead, ~52 s)
because Fisher scoring converges from >= 4 nm away (measured, tests/test_twin.py)."""
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter

from .physics import cart_to_polar, polar_to_cart
from .twin import fit_local


def _prep(a, sigma):
    a = gaussian_filter(a, sigma, axes=(-2, -1))
    a = a - a.mean(axis=(-2, -1), keepdims=True)
    return a / np.sqrt((a * a).sum(axis=(-2, -1), keepdims=True))


def global_search(F, y, poisson=True, df_range=(-210.0, 20.0), df_step=3.0, A_max=48.0, A_step=6.0, ang_step=15.0,
                  sigma=1.5, n_refine=3, batch=64):
    y = np.asarray(y, float)
    yl = _prep(y, sigma)
    combos = [(0.0, 0.0)] + [(A, t) for A in np.arange(A_step, A_max + 1e-9, A_step) for t in np.arange(0, 180, ang_step)]
    cart = np.array([polar_to_cart(A, t) for A, t in combos])
    AF = np.exp(-1j * F.dchi_ddf[None] * (cart[:, 0, None, None] * F.c2[None] + cart[:, 1, None, None] * F.s2[None])).astype(np.complex64)
    cand = []
    for d in np.arange(df_range[0], df_range[1] + 1e-9, df_step):
        W, _ = F._W(d, 0.0, 0.0)
        W = W.astype(np.complex64)
        for i in range(0, len(combos), batch):
            psi = sfft.ifft2(AF[i:i + batch] * W, workers=-1)
            I = F.crop(psi.real**2 + psi.imag**2)
            r = (_prep(I, sigma) * yl).sum(axis=(-2, -1))
            j = int(np.argmax(r))
            cand.append((-float(r[j]), float(d), *cart[i + j]))
    cand.sort()
    seen, best = [], None
    for _, d, Ax, Ay in cand:
        if any(abs(d - s[0]) < 5 and np.hypot(Ax - s[1], Ay - s[2]) < 6 for s in seen):
            continue
        seen.append((d, Ax, Ay))
        r = fit_local(F, y, (d, Ax, Ay), poisson)
        if best is None or r.nll < best.nll:
            best = r
        if len(seen) >= n_refine:
            break
    return dict(defocus_nm=best.defocus_nm, astigmatism_nm=best.astigmatism_nm, astigmatism_deg=best.astigmatism_deg, nll=best.nll)
