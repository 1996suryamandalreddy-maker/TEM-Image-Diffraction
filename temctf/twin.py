"""Digital-twin TEM image model and fitters (Version 2).

TwinField reproduces js/sim.js computeTEM for one specimen field (exit wave from simulate.dump), with analytic
derivatives of the image with respect to theta = (defocus, Ax, Ay [, tx, ty]):

    W = FFT(exit) * Et * Es(df) * exp(-i chi(df, Ax, Ay)) [* exp(-2 pi i (kx tx + ky ty))]
    psi = IFFT(W),  I = |psi|^2 cropped 256 -> 224
    dW/dtheta = W * (-i dchi/dtheta + dlnEs/dtheta)          dI/dtheta = 2 Re(conj(psi) IFFT(dW/dtheta))

Fit: maximum likelihood with mu = s * I (s = intensity scale, a nuisance parameter).
    Poisson data: Fisher scoring  F = sum (dmu/da dmu/db) / mu,  U = sum (y/mu - 1) dmu/da   (== IRLS)
    noise-free data: Gauss-Newton on least squares.
F also gives the Cramér-Rao covariance (the nuisance s is kept in F and marginalised by inverting the full matrix).
Each iteration costs one forward and three derivative FFTs (~5 ms on 16 CPU threads).
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.fft as sfft

from . import physics
from .physics import cart_to_polar, polar_to_cart

FFT_WORKERS = -1


class TwinField:
    def __init__(self, exit_wave, meta):
        self.meta = meta
        self.n, self.c, self.dx = meta["n"], meta["c"], meta["dx"]
        self.lam, self.Cs, self.D, self.conv = meta["lam"], meta["Cs"], meta["D"], meta["conv"]
        self.o = (self.n - self.c) // 2
        self.EX = sfft.fft2(np.asarray(exit_wave, complex), workers=FFT_WORKERS)
        f = np.fft.fftfreq(self.n, self.dx)
        self.kx, self.ky = np.meshgrid(f, f)
        self.k2 = self.kx**2 + self.ky**2
        self.k = np.sqrt(self.k2)
        self.phi = np.arctan2(self.ky, self.kx)
        self.Et = physics.envelope_temporal(self.k2, self.lam, self.D)
        self.EXEt = self.EX * self.Et
        self.c2, self.s2 = np.cos(2 * self.phi), np.sin(2 * self.phi)
        self.dchi_ddf = np.pi * self.lam * self.k2 * 10.0          # rad / nm
        self.cs_chi = 0.5 * np.pi * self.Cs * self.lam**3 * self.k2**2
        self.es_a = (np.pi * self.conv / self.lam) ** 2
        self.mtf = None              # V3: optional detector blur / motion blur (set_mtf); None = sharp (V2 model)
        self.mtf_params = (0.0, 0.0, 0.0)

    # -------------------------------------------------------------- V3: image blur after |psi|^2
    def set_mtf(self, sigma_px=0.0, drift_px=0.0, drift_deg=0.0):
        """Intensity transfer applied after |psi|^2 (on the full n x n grid, then cropped):
        detector blur  exp(-2 pi^2 sigma^2 f^2)            (Gaussian PSF, sigma in pixels)
        motion blur    sinc(drift * f . u)                 (uniform linear drift of `drift_px` pixels along drift_deg
                                                            during the exposure; np.sinc(x) = sin(pi x)/(pi x))
        f in cycles per pixel. A rigid stage offset is NOT a blur: it is a translation (fit_local(shift=True))."""
        self.mtf_params = (float(sigma_px), float(drift_px), float(drift_deg))
        if sigma_px <= 0 and drift_px <= 0:
            self.mtf = None
            return
        f = np.fft.fftfreq(self.n)
        fx, fy = np.meshgrid(f, f)
        H = np.exp(-2 * np.pi**2 * sigma_px**2 * (fx**2 + fy**2))
        if drift_px > 0:
            t = np.radians(drift_deg)
            H = H * np.sinc(drift_px * (fx * np.cos(t) + fy * np.sin(t)))
        self.mtf = H

    def _blur(self, a):
        if self.mtf is None:
            return a
        return sfft.ifft2(sfft.fft2(a, axes=(-2, -1), workers=FFT_WORKERS) * self.mtf, axes=(-2, -1), workers=FFT_WORKERS).real

    @classmethod
    def from_dump(cls, outdir, job_id):
        from .simulate import load
        m, a = load(outdir, job_id)
        return cls(a["exit"], m)

    # -------------------------------------------------------------- forward model
    def _W(self, df, Ax, Ay, tx=0.0, ty=0.0):
        g = df * 10.0 * self.lam * self.k + self.Cs * self.lam**3 * self.k**3
        Es = np.exp(-self.es_a * g * g)
        chi = self.dchi_ddf * (df + Ax * self.c2 + Ay * self.s2) + self.cs_chi
        W = self.EXEt * Es * np.exp(-1j * chi)
        if tx or ty:
            W = W * np.exp(-2j * np.pi * (self.kx * tx + self.ky * ty))
        dlnEs = -2 * self.es_a * g * (10.0 * self.lam * self.k)   # d ln Es / d df (per nm)
        return W, dlnEs

    def crop(self, a):
        return a[..., self.o:self.o + self.c, self.o:self.o + self.c]

    def image(self, df, Ax=0.0, Ay=0.0, tx=0.0, ty=0.0):
        W, _ = self._W(df, Ax, Ay, tx, ty)
        psi = sfft.ifft2(W, workers=FFT_WORKERS)
        return self.crop(self._blur(psi.real**2 + psi.imag**2))

    def image_polar(self, df, A, ang):
        return self.image(df, *polar_to_cart(A, ang))

    def image_and_jac(self, theta, shift=False):
        """I (c,c) and dI/dtheta (p,c,c) for theta = (df, Ax, Ay[, tx, ty]) (nm, nm, nm[, Å, Å])."""
        df, Ax, Ay = theta[:3]
        tx, ty = (theta[3], theta[4]) if shift else (0.0, 0.0)
        W, dlnEs = self._W(df, Ax, Ay, tx, ty)
        D = [W * (-1j * self.dchi_ddf + dlnEs), W * (-1j * self.dchi_ddf * self.c2), W * (-1j * self.dchi_ddf * self.s2)]
        if shift:
            D += [W * (-2j * np.pi * self.kx), W * (-2j * np.pi * self.ky)]
        stack = sfft.ifft2(np.stack([W] + D), workers=FFT_WORKERS, axes=(-2, -1))
        if self.mtf is None:
            psi = self.crop(stack[0])
            dpsi = self.crop(stack[1:])
            I = psi.real**2 + psi.imag**2
            J = 2 * (psi.real[None] * dpsi.real + psi.imag[None] * dpsi.imag)
            return I, J
        psi, dpsi = stack[0], stack[1:]       # blur acts on intensities (linear): blur I and each dI/dtheta
        I = self._blur(psi.real**2 + psi.imag**2)
        J = self._blur(2 * (psi.real[None] * dpsi.real + psi.imag[None] * dpsi.imag))
        return self.crop(I), self.crop(J)


# ------------------------------------------------------------------ likelihood
def poisson_nll(I, y):
    """Poisson NLL (up to a constant) with the scale profiled out: s = sum y / sum I."""
    s = y.sum() / I.sum()
    mu = np.maximum(s * I, 1e-12)
    return float((mu - y * np.log(mu)).sum()), s


def poisson_deviance_per_px(I, y):
    s = y.sum() / I.sum()
    mu = np.maximum(s * I, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(2 * (t - (y - mu)).sum() / y.size)


@dataclass
class TwinResult:
    defocus_nm: float
    Ax_nm: float
    Ay_nm: float
    nll: float
    scale: float
    iterations: int
    converged: bool
    cov: np.ndarray = field(repr=False, default=None)    # covariance of (df, Ax, Ay[, tx, ty])
    theta: np.ndarray = field(repr=False, default=None)
    chi2_red: float = np.nan        # Pearson chi^2 per pixel (Poisson) / relative rms residual (noise-free)
    starts: int = 1

    @property
    def astigmatism_nm(self):
        return float(np.hypot(self.Ax_nm, self.Ay_nm))

    @property
    def astigmatism_deg(self):
        return float(cart_to_polar(self.Ax_nm, self.Ay_nm)[1])

    def sigmas(self):
        """1-sigma of (df, A1, axis_deg) by the delta method from the Cartesian covariance."""
        if self.cov is None:
            return np.nan, np.nan, np.nan
        C = self.cov[:3, :3]
        Ax, Ay = self.Ax_nm, self.Ay_nm
        A = max(np.hypot(Ax, Ay), 1e-9)
        gA = np.array([0, Ax / A, Ay / A])
        gt = np.array([0, -Ay / A**2, Ax / A**2]) * 0.5 * 180 / np.pi   # d axis(deg) / d(Ax, Ay)
        s_ang = float(np.sqrt(max(gt @ C @ gt, 0)))
        return float(np.sqrt(C[0, 0])), float(np.sqrt(max(gA @ C @ gA, 0))), (s_ang if A > 1e-6 else 90.0)


def fit_local(F: TwinField, y, theta0, poisson=True, shift=False, max_iter=40, tol=1e-6):
    """Fisher scoring (Poisson) or Gauss-Newton (noise-free) from theta0 = (df, Ax, Ay[, tx, ty])."""
    y = np.asarray(y, float)
    th = np.array(theta0, float)
    if shift and len(th) == 3:
        th = np.r_[th, 0.0, 0.0]
    p = len(th)

    def objective(I):
        if poisson:
            return poisson_nll(I, y)
        s = (I * y).sum() / (I * I).sum()
        return float(((y - s * I) ** 2).sum()), s

    I, J = F.image_and_jac(th, shift)
    L, s = objective(I)
    it, conv = 0, False
    for it in range(1, max_iter + 1):
        mu = np.maximum(s * I, 1e-12)
        dmu = np.concatenate([s * J, I[None]], axis=0).reshape(p + 1, -1)   # last row: d mu / d s
        w = (1.0 / mu).ravel() if poisson else np.ones(mu.size)
        r = (y - mu).ravel()
        Fm = (dmu * w) @ dmu.T
        U = (dmu * w) @ r
        try:
            step = np.linalg.solve(Fm, U)
        except np.linalg.LinAlgError:
            break
        # cap the step: one Fisher step must not jump a ring order
        lim = np.r_[2.0, 2.0, 2.0, [0.5] * (p - 3)]
        sc = min(1.0, float(np.min(lim / (np.abs(step[:p]) + 1e-12))))
        accepted = False
        for _ in range(12):
            tn = th + sc * step[:p]
            In, Jn = F.image_and_jac(tn, shift)
            Ln, sn = objective(In)
            if Ln <= L + 1e-9 * abs(L):
                accepted = True
                break
            sc *= 0.5
        if not accepted:
            conv = True   # no decrease possible along the scoring direction: at the optimum to numerical precision
            break
        dL = L - Ln
        th, I, J, L, s = tn, In, Jn, Ln, sn
        if np.max(np.abs(sc * step[:3])) < 1e-5 or dL < tol * max(1.0, abs(L)) * 1e-6:
            conv = True
            break
    # covariance (Poisson: Cramér-Rao from the Fisher information; noise-free: not statistical -> scaled by residual)
    mu = np.maximum(s * I, 1e-12)
    dmu = np.concatenate([s * J, I[None]], axis=0).reshape(p + 1, -1)
    if poisson:
        Fm = (dmu / mu.ravel()) @ dmu.T
        chi2 = float((((y - mu) ** 2) / mu).mean())
        cov = np.linalg.pinv(Fm)[:p, :p]
    else:
        res = (y - mu).ravel()
        sig2 = res @ res / max(res.size - p - 1, 1)
        cov = np.linalg.pinv(dmu @ dmu.T)[:p, :p] * sig2
        chi2 = float(np.sqrt((res**2).mean()) / y.std())
    return TwinResult(float(th[0]), float(th[1]), float(th[2]), float(L), float(s), it, conv, cov, th, chi2)


def expected_chi2_band(n_px, k=6.0, extra=0.02):
    """Pearson chi^2/px for a correct Poisson model is 1 +- sqrt(2/n); allow k sigma plus a small model tolerance."""
    return 1 - k * np.sqrt(2 / n_px) - extra, 1 + k * np.sqrt(2 / n_px) + extra


# ------------------------------------------------------------------ hybrid fit
def fit_hybrid(F: TwinField, y, init, poisson=True, df_offsets=(0.0, -1.5, 1.5, -3.0, 3.0), expand=True,
               global_fallback=None):
    """Blind estimate -> local Fisher-scoring starts -> quality check -> wider starts -> optional global fallback.

    init: dict with defocus_nm, astigmatism_nm, astigmatism_deg (e.g. blind fit). Returns (TwinResult, info)."""
    Ax0, Ay0 = polar_to_cart(init["astigmatism_nm"], init["astigmatism_deg"])
    lo, hi = expected_chi2_band(y.size)
    info = {"stage": "local", "n_starts": 0}

    def run(starts):
        best = None
        for th0 in starts:
            r = fit_local(F, y, th0, poisson)
            info["n_starts"] += 1
            if best is None or r.nll < best.nll:
                best = r
        return best

    def ok(r):
        return (lo <= r.chi2_red <= hi) if poisson else (r.chi2_red < 1e-3)

    best = run([(init["defocus_nm"] + d, Ax0, Ay0) for d in df_offsets])
    if not ok(best) and expand:
        info["stage"] = "expanded"
        starts = [(init["defocus_nm"] + d, Ax0 + ax, Ay0 + ay) for d in np.arange(-12, 12.1, 3)
                  for ax in (-4, 0, 4) for ay in (-4, 0, 4)]
        r = run(starts)
        best = r if r.nll < best.nll else best
    if not ok(best) and global_fallback is not None:
        info["stage"] = "global"
        g = global_fallback(y)
        r = fit_local(F, y, (g["defocus_nm"], *polar_to_cart(g["astigmatism_nm"], g["astigmatism_deg"])), poisson)
        best = r if r.nll < best.nll else best
    info["quality_ok"] = bool(ok(best))
    info["chi2_band"] = (lo, hi)
    best.starts = info["n_starts"]
    return best, info


# ------------------------------------------------------------------ compatibility test
def lowpass_ncc(a, b, sigma=1.5):
    from scipy.ndimage import gaussian_filter
    a = gaussian_filter(np.asarray(a, float), sigma); b = gaussian_filter(np.asarray(b, float), sigma)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def phase_correlation_shift(a, b, upsample=20):
    """Sub-pixel translation of b relative to a (rows, cols) by phase correlation + local upsampled DFT."""
    a = np.asarray(a, float) - np.mean(a); b = np.asarray(b, float) - np.mean(b)
    R = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    R /= np.abs(R) + 1e-12
    c = np.real(np.fft.ifft2(R))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape
    peak = float(c[i, j])
    # local upsampled DFT around the integer peak
    di = (i + n0 // 2) % n0 - n0 // 2; dj = (j + n1 // 2) % n1 - n1 // 2
    u = np.linspace(-1, 1, 2 * upsample + 1)
    ky = np.fft.fftfreq(n0); kx = np.fft.fftfreq(n1)
    Ey = np.exp(2j * np.pi * np.outer(di + u, ky)); Ex = np.exp(2j * np.pi * np.outer(kx, dj + u))
    up = np.real(Ey @ R @ Ex) / R.size
    a2, b2 = np.unravel_index(np.argmax(up), up.shape)
    return float(di + u[a2]), float(dj + u[b2]), peak


def compatibility(F: TwinField, y, init, null_fields=(), sigma=1.5, z_min=8.0):
    """Is image y a view of field F? Correlate y with the twin image at the blind optics and compare with the same
    statistic for other fields (null). Returns dict(r, null_mean, null_sd, z, compatible, shift_px)."""
    Ax, Ay = polar_to_cart(init["astigmatism_nm"], init["astigmatism_deg"])
    sim = F.image(init["defocus_nm"], Ax, Ay)
    r = lowpass_ncc(y, sim, sigma)
    nulls = [lowpass_ncc(y, G.image(init["defocus_nm"], Ax, Ay), sigma) for G in null_fields]
    if len(nulls) >= 2:
        m, sd = float(np.mean(nulls)), float(max(np.std(nulls, ddof=1), 0.01))
    else:
        m, sd = 0.0, 0.03   # conservative default from 9 independent fields (V1: |r| < 0.02)
    z = (r - m) / sd
    sh = phase_correlation_shift(sim, y)
    return dict(r=r, null_mean=m, null_sd=sd, z=float(z), compatible=bool(z >= z_min), shift_px=(sh[0], sh[1]))


# ------------------------------------------------------------------ V3: registration, blur search
def registered_image(F: TwinField, y, df, Ax, Ay, max_shift_px=40.0):
    """Twin image at the given optics, translated onto y by phase correlation. Returns (image, (tx, ty) Å, shift px).
    Sign convention (scripts/experiments/v3_twin_shift_sign.py): a twin translation tx = +d px appears as a phase-
    correlation column shift of -d, so tx = -cols * dx, ty = -rows * dx."""
    sim = F.image(df, Ax, Ay)
    rows, cols, _ = phase_correlation_shift(sim, y)
    if np.hypot(rows, cols) > max_shift_px:
        return sim, (0.0, 0.0), (rows, cols)
    tx, ty = -cols * F.dx, -rows * F.dx
    return F.image(df, Ax, Ay, tx, ty), (tx, ty), (rows, cols)


def compatibility_registered(F: TwinField, y, init, null_fields=(), sigma=1.5, z_min=8.0):
    """compatibility() after translating each candidate (the field AND every null field) onto the image: tests whether
    the specimen is in view at ANY lateral offset, not at exactly the dumped stage position. A large z is evidence that
    the field is the imaged specimen (up to the fitted shift); it is not proof of the stage coordinate."""
    Ax, Ay = polar_to_cart(init["astigmatism_nm"], init["astigmatism_deg"])
    sim, t, sh = registered_image(F, y, init["defocus_nm"], Ax, Ay)
    r = lowpass_ncc(y, sim, sigma)
    nulls = [lowpass_ncc(y, registered_image(G, y, init["defocus_nm"], Ax, Ay)[0], sigma) for G in null_fields]
    m, sd = (float(np.mean(nulls)), float(max(np.std(nulls, ddof=1), 0.01))) if len(nulls) >= 2 else (0.0, 0.03)
    z = (r - m) / sd
    return dict(r=r, null_mean=m, null_sd=sd, z=float(z), compatible=bool(z >= z_min), shift_px=sh, shift_A=t)


BLUR_GRID = dict(sigma=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0), drift=(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0),
                 angle=tuple(range(0, 180, 15)))


def search_blur(F: TwinField, y, theta, poisson=True, grid=BLUR_GRID):
    """Profile likelihood over detector blur (sigma) and linear drift (length, direction) with the optics fixed at theta.
    Separable two-step search: drift (length x direction) at sigma 0, then sigma at the best drift. Returns
    (sigma_px, drift_px, drift_deg, nll). Restores the field's previous MTF."""
    old = F.mtf_params
    shift = len(theta) > 3

    def nll(sg, d, ang):
        F.set_mtf(sg, d, ang)
        I = F.image(*theta[:3], *(theta[3:5] if shift else (0.0, 0.0)))
        if poisson:
            return poisson_nll(I, y)[0]
        s = (I * y).sum() / (I * I).sum()
        return float(((y - s * I) ** 2).sum())
    best = (0.0, 0.0, 0.0, nll(0, 0, 0))
    for d in grid["drift"][1:]:
        for ang in grid["angle"]:
            v = nll(0.0, d, ang)
            if v < best[3]:
                best = (0.0, d, ang, v)
    for sg in grid["sigma"][1:]:
        v = nll(sg, best[1], best[2])
        if v < best[3]:
            best = (sg, best[1], best[2], v)
    F.set_mtf(*old)
    return best
