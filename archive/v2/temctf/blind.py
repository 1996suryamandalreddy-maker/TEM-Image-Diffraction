"""Blind (specimen-independent) CTF fitter, Version 2.

Model of the (Welch) power spectrum on the half-plane annulus kmin..kmax:
    S(k, phi) = b(k) + a(k) * sin^2( chi(k, phi; df, Ax, Ay) + alpha )
b, a: radial hat-spline coefficients (background; envelope x specimen spectrum), solved exactly by weighted linear
least squares for every trial optics (variable projection). alpha: global amplitude-contrast phase, fixed (default 0;
a *free radial* c(k) sin 2chi term is degenerate with defocus - V1 negative result, kept out).

Search: (1) dense polar grid of the correlation of (P-b)/b with -cos 2chi, evaluated as BLAS products (chi separates
into defocus and astigmatism parts); (2) refinement of the best distinct candidates in Cartesian (df, Ax, Ay) with a
trust-region least-squares solver (scipy least_squares, 'trf') or Nelder-Mead (V1-like, for the ablation).
Uncertainty: covariance from the variable-projection Jacobian, inflated by a factor kappa calibrated on independent
simulations (Welch pixels are correlated, so the raw LS covariance is optimistic).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, minimize

from . import physics
from .physics import cart_to_polar, polar_to_cart
from .spectrum import SpectrumGrid, welch_spectrum


@dataclass
class BlindConfig:
    pixel_A: float = 0.892857
    kV: float = 200.0
    Cs_mm: float = 1.2
    tile: int = 160
    stride: int = 32             # V2 defaults chosen on the VAL split (results/blind_ablation_val.json, "combo2")
    window: str = "tukey"
    kmin: float = 0.10
    kmax: float = 0.62
    knot_step: float = 0.08
    mask: str = "ratio"          # 'ratio' | 'robust' | 'none'
    mask_thresh: float = 6.0
    weight: str = "inv_b2"       # 'inv_b2' | 'uniform'
    amp_phase: float = 0.0       # fixed amplitude-contrast phase (rad)
    df_range: tuple = (-450.0, 200.0)    # wide: the narrow (-250, 60) grid failed outside it (stress_defocus)
    df_step: float = 1.0
    A_max: float = 50.0
    A_step: float = 2.0
    ang_step: float = 6.0
    n_refine: int = 4
    optimizer: str = "trf"       # 'trf' | 'nelder-mead'
    param: str = "cart"          # 'cart' | 'polar'
    df_bias_nm: float = 0.0      # subtracted from the raw defocus (calibration.py)
    kappa: float = 1.0           # covariance inflation for df (calibration.py)
    sigma0_nm: float = 0.0       # df error floor (model error), added in quadrature
    kappa_A: float = 1.0         # same for A1 (also applied to the axis)
    sigma0_A_nm: float = 0.0


@dataclass
class BlindResult:
    defocus_nm: float
    astigmatism_nm: float
    astigmatism_deg: float
    raw_defocus_nm: float
    Ax_nm: float
    Ay_nm: float
    rss: float
    corr: float
    margin: float                # relative RSS gap to the best distinct alternative (ring-order ambiguity)
    spot_frac: float
    sigma_df: float = np.nan
    sigma_A: float = np.nan
    sigma_ang: float = np.nan
    n_eval: int = 0
    candidates: list = field(default_factory=list, repr=False)

    def as_dict(self):
        d = {k: v for k, v in self.__dict__.items() if k != "candidates"}
        return d


class BlindCTF:
    def __init__(self, cfg: BlindConfig = None, **kw):
        self.cfg = cfg or BlindConfig(**kw)
        c = self.cfg
        self.lam, self.Cs = physics.wavelength_A(c.kV), c.Cs_mm * 1e7
        self.G = SpectrumGrid(c.tile, c.pixel_A, c.kmin, c.kmax)
        self.knots = np.arange(c.kmin, c.kmax + c.knot_step, c.knot_step)
        self.H = np.clip(1 - np.abs(self.G.k[:, None] - self.knots[None, :]) / c.knot_step, 0, None)
        g = self.G
        self.c2, self.s2 = np.cos(2 * g.phi), np.sin(2 * g.phi)
        self.base = np.pi * self.lam * g.k2 * 10.0
        self.cs_chi = 0.5 * np.pi * self.Cs * self.lam**3 * g.k2**2

    # ------------------------------------------------------------ data
    def prepare(self, img):
        c = self.cfg
        Pfull, _ = welch_spectrum(img, c.tile, c.stride, c.window)
        P = Pfull[self.G.sel]
        if c.mask != "none":
            P, bad = self.G.mask_spots(P, c.mask_thresh, mode=c.mask)
        else:
            bad = np.zeros(P.shape, bool)
        b = self.G.radial_background(P)
        w = 1.0 / b**2 if c.weight == "inv_b2" else np.full_like(P, 1.0 / np.mean(b) ** 2)
        return P, b, w, float(bad.mean())

    def chi(self, df, Ax, Ay):
        return self.base * (df + Ax * self.c2 + Ay * self.s2) + self.cs_chi

    def model_matrix(self, df, Ax, Ay):
        s2 = np.sin(self.chi(df, Ax, Ay) + self.cfg.amp_phase) ** 2
        return np.concatenate([self.H, self.H * s2[:, None]], axis=1)

    def residuals(self, P, w, df, Ax, Ay):
        X = self.model_matrix(df, Ax, Ay)
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], P * sw, rcond=None)
        return (P - X @ beta) * sw, beta

    # ------------------------------------------------------------ global search
    def grid(self, Q, dfs, As, angs, keep=2):
        lam, k2, phi = self.lam, self.G.k2, self.G.phi
        Qw = Q - Q.mean()
        Cd = np.pi * lam * k2[None, :] * dfs[:, None] * 10 + self.cs_chi[None, :] + self.cfg.amp_phase
        combos = [(0.0, 0.0)] + [(A, t) for A in As if A > 0 for t in angs]
        Ce = np.stack([np.pi * lam * k2 * (A * 10) * np.cos(2 * (phi - np.deg2rad(t))) for A, t in combos], axis=1)
        c2d, s2d, c4d, s4d = np.cos(2 * Cd), np.sin(2 * Cd), np.cos(4 * Cd), np.sin(4 * Cd)
        c2e, s2e, c4e, s4e = np.cos(2 * Ce), np.sin(2 * Ce), np.cos(4 * Ce), np.sin(4 * Ce)
        n = len(k2)
        num = -(c2d @ (Qw[:, None] * c2e) - s2d @ (Qw[:, None] * s2e))
        mean = (c2d @ c2e - s2d @ s2e) / n
        sq = 0.5 * n + 0.5 * (c4d @ c4e - s4d @ s4e)
        sc = num / np.sqrt(np.maximum(sq - n * mean**2, 1e-9))
        best = []
        for j in range(sc.shape[1]):
            for i in np.argsort(-sc[:, j])[:keep]:
                best.append((-float(sc[i, j]), float(dfs[i]), *combos[j]))
        best.sort()
        return best

    # ------------------------------------------------------------ fit
    def fit(self, img, df_range=None):
        c = self.cfg
        P, b, w, spot_frac = self.prepare(img)
        Q = (P - b) / b
        dr = df_range or c.df_range
        cand = self.grid(Q, np.arange(dr[0], dr[1] + 1e-9, c.df_step), np.arange(0, c.A_max + 1e-9, c.A_step),
                         np.arange(0, 180, c.ang_step))
        seen, res, nev = [], [], 0
        for s, d, A, t in cand:
            if any(abs(d - q[0]) < 6 and abs(A - q[1]) < 6 and (max(A, q[1]) < 6 or abs(physics.angle_diff_deg(t, q[2])) < 20)
                   for q in seen):
                continue
            seen.append((d, A, t))
            x0 = np.array([d, *polar_to_cart(max(A, 0.5), t)])
            r = self._refine(P, w, x0)
            nev += r[2]
            res.append((r[0], r[1], s))
            if len(seen) >= c.n_refine:
                break
        res.sort(key=lambda q: q[0])
        rss, x, s0 = res[0]
        # ring-order ambiguity: RSS gap to the best DISTINCT solution (> 3 nm away in defocus or in (Ax, Ay))
        distinct = [q for q in res[1:] if abs(q[1][0] - x[0]) > 3 or np.hypot(q[1][1] - x[1], q[1][2] - x[2]) > 3]
        margin = float(distinct[0][0] / rss - 1) if distinct else np.inf
        A, ang = cart_to_polar(x[1], x[2])
        sig = self.uncertainty(P, w, x)
        sig = (float(np.hypot(c.kappa * sig[0], c.sigma0_nm)), float(np.hypot(c.kappa_A * sig[1], c.sigma0_A_nm)),
               float(np.degrees(np.arctan2(np.hypot(c.kappa_A * sig[1], c.sigma0_A_nm), 2 * max(A, 1e-9)))) if A > 0 else 90.0)
        out = BlindResult(defocus_nm=float(x[0] - c.df_bias_nm), astigmatism_nm=float(A), astigmatism_deg=float(ang),
                          raw_defocus_nm=float(x[0]), Ax_nm=float(x[1]), Ay_nm=float(x[2]), rss=float(rss), corr=-s0,
                          margin=margin, spot_frac=spot_frac, sigma_df=sig[0], sigma_A=sig[1], sigma_ang=sig[2], n_eval=nev,
                          candidates=[(float(q[0]), q[1].tolist()) for q in res])
        return out

    def _refine(self, P, w, x0):
        c = self.cfg
        if c.param == "polar":
            to_cart = lambda p: np.array([p[0], *polar_to_cart(p[1], p[2])])
            A0, t0 = cart_to_polar(x0[1], x0[2])
            p0 = np.array([x0[0], A0, t0])
            fun = lambda p: self.residuals(P, w, *to_cart(p))[0]
        else:
            to_cart = lambda p: p
            p0 = x0
            fun = lambda p: self.residuals(P, w, *p)[0]
        if c.optimizer == "trf":
            r = least_squares(fun, p0, method="trf", x_scale=np.array([1.0, 1.0, 1.0 if c.param == "cart" else 5.0]),
                              diff_step=1e-4, xtol=1e-8, ftol=1e-10, max_nfev=200)
            x = to_cart(r.x); rss = float(r.fun @ r.fun); nev = r.nfev
        else:
            f = lambda p: float(np.sum(fun(p) ** 2))
            simplex = [p0, p0 + [2, 0, 0], p0 + [0, 2, 0], p0 + [0, 0, 2 if c.param == "cart" else 8]]
            r = minimize(f, p0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-9, maxiter=600, initial_simplex=simplex))
            x = to_cart(r.x); rss = float(r.fun); nev = r.nfev
        return rss, np.asarray(x, float), nev

    def uncertainty(self, P, w, x, h=1e-3):
        """Raw 1-sigma (df, A1, axis) from the Gauss-Newton covariance s^2 (J^T J)^-1 (Cartesian -> polar). fit() then
        applies the calibrated inflation and floors; the axis sigma there is the small-angle sigma_A / (2 A1)."""
        r0, _ = self.residuals(P, w, *x)
        J = np.empty((r0.size, 3))
        for i in range(3):
            e = np.zeros(3); e[i] = h
            J[:, i] = (self.residuals(P, w, *(x + e))[0] - self.residuals(P, w, *(x - e))[0]) / (2 * h)
        dof = max(r0.size - 3 - 2 * len(self.knots), 1)
        s2 = (r0 @ r0) / dof
        try:
            C = np.linalg.inv(J.T @ J) * s2
        except np.linalg.LinAlgError:
            return np.nan, np.nan, np.nan
        Ax, Ay = x[1], x[2]
        A = max(np.hypot(Ax, Ay), 1e-9)
        gA = np.array([0, Ax / A, Ay / A])
        gt = np.array([0, -Ay / A**2, Ax / A**2]) * 0.5 * 180 / np.pi
        return float(np.sqrt(C[0, 0])), float(np.sqrt(max(gA @ C @ gA, 0))), float(np.sqrt(max(gt @ C @ gt, 0)))

    def model_spectrum_2d(self, img, df, A, ang):
        """For display: measured (masked) spectrum and fitted model on the full tile grid (fftshifted, NaN outside)."""
        P, b, w, _ = self.prepare(img)
        Ax, Ay = polar_to_cart(A, ang)
        r, beta = self.residuals(P, w, df, Ax, Ay)
        M = self.model_matrix(df, Ax, Ay) @ beta
        T = self.cfg.tile
        out_P = np.full((T, T), np.nan); out_M = np.full((T, T), np.nan)
        out_P[self.G.sel] = P; out_M[self.G.sel] = M
        return np.fft.fftshift(out_P), np.fft.fftshift(out_M)
