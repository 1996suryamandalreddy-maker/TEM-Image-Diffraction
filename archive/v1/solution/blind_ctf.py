"""Blind CTF fitter: defocus and two-fold astigmatism from one TEM image, no knowledge of the specimen.

1. Power spectrum: Welch average of Hann-windowed tiles (overlapping), Bragg spots of crystals masked.
2. Global search: correlation of the normalised spectrum (P - b)/b with -cos 2chi over a dense
   (defocus, A1, axis) grid, evaluated as matrix products in chunks.
3. Refinement: profile weighted least squares. For given optics the spectrum model
       S(k, phi) = b(k) + a(k) sin^2 chi(k, phi) + c(k) sin 2chi(k, phi)
   is linear in radial hat-function coefficients of b, a, c (background, envelope x specimen spectrum, amplitude
   contrast), so they are solved exactly and only (defocus, A1, axis) are searched (Nelder-Mead).

chi follows TEM-view (js/physics.js chiFull): chi = pi lam k^2 (C1 + A1 cos 2(phi - phi_A)) + pi/2 Cs lam^3 k^4,
C1 < 0 underfocus, phi measured from +x (columns) towards +y (rows).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


def wavelength_A(kV):
    E = kV * 1e3
    return 12.2643 / np.sqrt(E * (1 + 0.978476e-6 * E))


class BlindCTF:
    def __init__(self, pixel_A=0.892857, kV=200, Cs_mm=1.2, tile=160, stride=16, kmin=0.07, kmax=0.54,
                 knot_step=0.05):
        self.pix, self.lam, self.Cs = pixel_A, wavelength_A(kV), Cs_mm * 1e7
        self.tile, self.stride, self.kmin, self.kmax, self.knot_step = tile, stride, kmin, kmax, knot_step
        T = tile
        f = np.fft.fftfreq(T, pixel_A)
        kx, ky = np.meshgrid(f, f)
        k = np.hypot(kx, ky)
        # half plane (the spectrum of a real image is centro-symmetric)
        half = (ky > 0) | ((ky == 0) & (kx > 0))
        self.sel = half & (k >= kmin) & (k <= kmax)
        self.k = k[self.sel]
        self.ph = np.arctan2(ky, kx)[self.sel]
        self.k2 = self.k**2
        self.win = np.outer(np.hanning(T), np.hanning(T))
        # radial hat functions
        self.knots = np.arange(kmin, kmax + knot_step, knot_step)
        self.H = np.clip(1 - np.abs(self.k[:, None] - self.knots[None, :]) / knot_step, 0, None)

    # ------------------------------------------------------------------ spectrum
    def spectrum(self, img):
        img = np.asarray(img, float)
        img = img / img.mean() - 1
        T, s = self.tile, self.stride
        n0, n1 = img.shape
        acc, m = 0, 0
        for y in range(0, n0 - T + 1, s):
            for x in range(0, n1 - T + 1, s):
                t = img[y:y + T, x:x + T]
                t = (t - t.mean()) * self.win
                acc = acc + np.abs(np.fft.fft2(t)) ** 2
                m += 1
        P = (acc / m)[self.sel]
        return self.mask_spots(P)

    def radial_bg(self, P, sigma_k=0.03):
        """Smooth radial background: azimuthal median in thin shells, smoothed along k."""
        edges = np.arange(self.kmin, self.kmax + 0.004, 0.004)
        idx = np.clip(np.digitize(self.k, edges) - 1, 0, len(edges) - 2)
        med = np.array([np.median(P[idx == i]) if np.any(idx == i) else np.nan for i in range(len(edges) - 1)])
        good = ~np.isnan(med)
        centers = 0.5 * (edges[1:] + edges[:-1])
        med = np.interp(centers, centers[good], med[good])
        lm = gaussian_filter1d(np.log(med), sigma_k / 0.004, mode="nearest")
        return np.exp(np.interp(self.k, centers, lm))

    def mask_spots(self, P, thresh=6.0):
        """Replace Bragg-spot pixels (far above their shell) by the shell background."""
        b = self.radial_bg(P)
        bad = P > thresh * b
        P = P.copy()
        P[bad] = b[bad]
        self.spot_frac = bad.mean()
        return P

    # ------------------------------------------------------------------ optics
    def chi(self, df_nm, A_nm, ang_deg, k2=None, ph=None):
        k2 = self.k2 if k2 is None else k2
        ph = self.ph if ph is None else ph
        lam = self.lam
        return np.pi * lam * k2 * (df_nm * 10 + A_nm * 10 * np.cos(2 * (ph - np.deg2rad(ang_deg)))) + 0.5 * np.pi * self.Cs * lam**3 * k2**2

    # ------------------------------------------------------------------ objectives
    def profile_rss(self, P, w, p, return_model=False, amp_phase=0.0):
        c = self.chi(*p) + amp_phase
        s2 = np.sin(c) ** 2
        X = np.concatenate([self.H, self.H * s2[:, None]], axis=1)
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], P * sw, rcond=None)
        r = (P - X @ beta) * sw
        if return_model:
            return X @ beta, beta
        return float(r @ r)

    def grid(self, Qw, dfs, As, angs, keep=2):
        """Correlation of Qw (zero mean) with m = -cos 2chi - mean, for every (df, A1, axis) on the grid.
        chi = Cd(df) + Ce(A1, axis) separates, so cos 2chi = cos2Cd cos2Ce - sin2Cd sin2Ce and every sum over pixels
        is a matrix product (ndf x npix) @ (npix x ncombo)."""
        lam, k2, ph = self.lam, self.k2, self.ph
        Cd = np.pi * lam * k2[None, :] * dfs[:, None] * 10 + 0.5 * np.pi * self.Cs * lam**3 * k2[None, :] ** 2
        combos = [(0.0, 0.0)] + [(A, t) for A in As if A > 0 for t in angs]
        Ce = np.stack([np.pi * lam * k2 * (A * 10) * np.cos(2 * (ph - np.deg2rad(t))) for A, t in combos], axis=1)
        c2d, s2d, c4d, s4d = np.cos(2 * Cd), np.sin(2 * Cd), np.cos(4 * Cd), np.sin(4 * Cd)
        c2e, s2e, c4e, s4e = np.cos(2 * Ce), np.sin(2 * Ce), np.cos(4 * Ce), np.sin(4 * Ce)
        n = len(k2)
        num = -(c2d @ (Qw[:, None] * c2e) - s2d @ (Qw[:, None] * s2e))       # sum m*Qw (Qw has zero mean)
        mean = (c2d @ c2e - s2d @ s2e) / n                                   # mean of cos 2chi
        sq = 0.5 * n + 0.5 * (c4d @ c4e - s4d @ s4e)                         # sum cos^2 2chi
        sc = num / np.sqrt(np.maximum(sq - n * mean**2, 1e-9))
        best = []
        for j in range(sc.shape[1]):
            for i in np.argsort(-sc[:, j])[:keep]:
                best.append((-float(sc[i, j]), float(dfs[i]), *combos[j]))
        best.sort()
        return best

    def fit(self, img, df_range=(-250.0, 60.0), df_step=1.0, A_max=50.0, A_step=2.0, ang_step=6.0, n_refine=6,
            verbose=False):
        P = self.spectrum(img)
        b = self.radial_bg(P)
        Q = (P - b) / b
        # weight: emphasise where rings are visible; the noise of an averaged periodogram is ~ S
        wq = np.ones_like(Q)
        Qw = (Q - Q.mean()) * wq
        dfs = np.arange(df_range[0], df_range[1] + 1e-9, df_step)
        As = np.arange(0, A_max + 1e-9, A_step)
        angs = np.arange(0, 180, ang_step)
        best = self.grid(Qw, dfs, As, angs)
        w = 1.0 / b**2
        f = lambda p: self.profile_rss(P, w, (p[0], abs(p[1]), p[2]))
        seen, res = [], []
        for s, d, A, t in best:
            if any(abs(d - q[0]) < 6 and abs(A - q[1]) < 6 and (max(A, q[1]) < 6 or abs((t - q[2] + 90) % 180 - 90) < 20) for q in seen):
                continue
            seen.append((d, A, t))
            r = minimize(f, [d, max(A, 0.5), t], method="Nelder-Mead",
                         options=dict(xatol=1e-3, fatol=1e-9, maxiter=600,
                                      initial_simplex=[[d, max(A, .5), t], [d + 2, max(A, .5), t], [d, A + 2, t], [d, max(A, .5), t + 8]]))
            res.append((float(r.fun), r.x, s))
            if len(seen) >= n_refine:
                break
        res.sort(key=lambda q: q[0])
        L, (d, A, t), s0 = res[0]
        if A < 0:
            A, t = -A, t + 90
        out = dict(defocus_nm=float(d), astigmatism_nm=float(A), astigmatism_deg=float(t % 180), rss=L,
                   rss_ratio=float(res[1][0] / L) if len(res) > 1 else float("inf"), corr=-s0, spot_frac=float(self.spot_frac))
        if verbose:
            out["grid"] = best[:6]
            out["refined"] = [(round(q[0] / L, 4), np.round(q[1], 2).tolist()) for q in res]
        return out
