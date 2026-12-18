"""Analysis-by-synthesis CTF fit: Poisson maximum likelihood of the image through TEM-view's own image formation.

Works because every challenge image shows the same specimen field (au, stage 0,0, 20 nm): the exit wave is known
(dump_exit.mjs) and only defocus, A1 and its axis are unknown.

1. coarse global grid (defocus x A1 x axis) on low-passed images, normalised cross-correlation;
2. Nelder-Mead refinement of the best distinct candidates on the full Poisson likelihood.
"""
import numpy as np
import scipy.fft as sfft
from scipy.optimize import minimize
from twin_model import TwinTEM


class TwinFitter:
    def __init__(self, model=None):
        self.M = M = model or TwinTEM()
        lam = M.lam
        self.t2 = lam**2 * M.k2
        self.pref = 2 * np.pi / lam
        self.EX = M.EX.astype(np.complex128)
        self._astig = {}

    # ------------------------------------------------------------------ forward model
    def _base(self, df_nm):
        """Everything that depends on defocus only: exit wave x envelopes x exp(-i chi_isotropic)."""
        M, lam, d = self.M, self.M.lam, df_nm * 10.0
        g = d * lam * M.k + M.Cs * lam**3 * M.k * M.k2
        Es = np.exp(-((np.pi * M.conv / lam) ** 2) * g * g)
        chi = self.pref * (0.5 * self.t2 * d + 0.25 * self.t2**2 * M.Cs)
        return self.EX * (M.Et * Es) * np.exp(-1j * chi)

    def _astig_f(self, A_nm, ang_deg):
        return np.exp(-1j * self.pref * 0.5 * self.t2 * (A_nm * 10.0) * np.cos(2 * (self.M.ph - np.deg2rad(ang_deg))))

    def _crop(self, w):
        M = self.M
        I = w.real**2 + w.imag**2
        return I[..., M.o:M.o + M.c, M.o:M.o + M.c]

    def image(self, df_nm, A_nm, ang_deg):
        return self._crop(sfft.ifft2(self._base(df_nm) * self._astig_f(A_nm, ang_deg), workers=-1))

    # ------------------------------------------------------------------ objectives
    @staticmethod
    def poisson_nll(I, y):
        s = y.sum() / I.sum()
        mu = np.maximum(s * I, 1e-12)
        return float((mu - y * np.log(mu)).sum())

    @staticmethod
    def sse_nll(I, y):
        """Noise-free data: least squares with free scale and offset (scaled for the optimiser)."""
        Ic = I - I.mean(); yc = y - y.mean()
        s = (Ic * yc).sum() / (Ic * Ic).sum()
        return float(((yc - s * Ic) ** 2).sum() / (yc * yc).sum() * 1e6)

    # ------------------------------------------------------------------ fitting
    def fit(self, y, poisson=True, df_range=(-200.0, 10.0), df_step=2.0, A_max=50.0, A_step=4.0, ang_step=10.0,
            lp_sigma_px=1.2, n_refine=4, verbose=False):
        y = np.asarray(y, float)
        M = self.M
        # low-pass for the coarse stage: widens the basins so a coarse grid cannot miss the optimum
        from scipy.ndimage import gaussian_filter
        def prep(a):
            a = gaussian_filter(a, lp_sigma_px, axes=(-2, -1))
            a = a - a.mean(axis=(-2, -1), keepdims=True)
            return a / np.sqrt((a * a).sum(axis=(-2, -1), keepdims=True))
        yl = prep(y)
        As = np.arange(A_step, A_max + 1e-9, A_step)
        angs = np.arange(0.0, 180.0, ang_step)
        combos = [(0.0, 0.0)] + [(a, t) for a in As for t in angs]
        key = (A_step, A_max, ang_step)
        if key not in self._astig:
            self._astig[key] = np.stack([self._astig_f(a, t) for a, t in combos]).astype(np.complex64)
        AF = self._astig[key]
        cand = []
        for d in np.arange(df_range[0], df_range[1] + 1e-9, df_step):
            B = self._base(d).astype(np.complex64)
            I = self._crop(sfft.ifft2(AF * B, workers=-1))
            r = (prep(I) * yl).sum(axis=(-2, -1))
            for j in np.argsort(-r)[:3]:
                cand.append((-float(r[j]), float(d), *combos[j]))
        cand.sort()
        obj = self.poisson_nll if poisson else self.sse_nll
        f = lambda p: obj(self.image(p[0], p[1], p[2]), y)
        seen, res = [], []
        for _, d, A, T in cand:
            if any(abs(d - s[0]) < 4 and abs(A - s[1]) < 5 and (max(A, s[1]) < 5 or abs((T - s[2] + 90) % 180 - 90) < 20) for s in seen):
                continue
            seen.append((d, A, T))
            r = minimize(f, [d, A, T], method="Nelder-Mead",
                         options=dict(xatol=1e-3, fatol=1e-6, maxiter=800,
                                      initial_simplex=[[d, A, T], [d + 1.5, A, T], [d, A + 2, T], [d, A, T + 6]]))
            res.append((float(r.fun), r.x))
            if len(seen) >= n_refine:
                break
        res.sort(key=lambda t: t[0])
        L, (d, A, T) = res[0]
        if A < 0:
            A, T = -A, T + 90
        out = dict(defocus_nm=float(d), astigmatism_nm=float(A), astigmatism_deg=float(T % 180), nll=L,
                   margin=float(res[1][0] - L) if len(res) > 1 else float("inf"))
        if verbose:
            out["candidates"] = [(round(c[0], 4), c[1], c[2], c[3]) for c in cand[:6]]
            out["refined"] = [(round(r[0] - L, 2), np.round(r[1], 2).tolist()) for r in res]
        return out


def cramer_rao(F, y, p, h=(0.05, 0.05, 0.2)):
    """1-sigma errors of (defocus, A1, axis) from the numerical Hessian of the Poisson NLL at the optimum p."""
    f = lambda q: F.poisson_nll(F.image(*q), y)
    p = np.asarray(p, float); n = 3; H = np.zeros((n, n)); f0 = f(p)
    for i in range(n):
        for j in range(i, n):
            ei = np.eye(n)[i] * h[i]; ej = np.eye(n)[j] * h[j]
            H[i, j] = H[j, i] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * h[i] * h[j])
    return np.sqrt(np.diag(np.linalg.inv(H)))
