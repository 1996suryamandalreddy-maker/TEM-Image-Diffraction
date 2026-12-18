"""Electron-optical physics in TEM-view's conventions (js/physics.js, js/sim.js, js/profile.js).

Units: lengths in Å inside the formulas; public arguments in nm where the challenge uses nm (defocus, A1).
Conventions (verified against the simulator to 1e-7, tests/test_physics.py):
    chi(k, phi) = (2 pi / lam) [ 1/2 theta^2 (C1 + A1 cos 2(phi - phi_A)) + 1/4 theta^4 Cs ],  theta = lam k
    C1 < 0 is underfocus; phi = atan2(ky, kx) with x = image column, y = image row (row index increases downward).
    Image wave: psi = IFFT[ FFT(exit) * Et * Es * exp(-i chi) ]  (note the minus sign, as js/sim.js lensWave).
    Temporal envelope   Et = exp(-1/2 pi^2 lam^2 Delta^2 k^4),  Delta = focal spread (Å)
    Spatial envelope    Es = exp(-(pi alpha / lam)^2 (C1 lam k + Cs lam^3 k^3)^2),  alpha = illumination semi-angle (rad)
    (TEM-view's Es uses the isotropic C1 only, not C1 + A1 cos 2phi; we reproduce that exactly.)
"""
import numpy as np

MC2_EV = 510998.95


def wavelength_A(kV):
    """Relativistic electron wavelength (Å), TEM-view formula."""
    V = kV * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.978476e-6 * V))


def focal_spread_A(kV=200.0, Cc_mm=1.2, dE_eV=0.7, dVV=1e-6, dII=5e-7):
    """Focal spread Delta (Å), js/profile.js focalSpread (generic200 defaults -> 28.6476 Å at 200 kV)."""
    E = kV * 1e3
    sE = dE_eV / 2.355 / E
    rel = (1 + E / MC2_EV) / (1 + E / (2 * MC2_EV))
    return Cc_mm * 1e7 * rel * np.sqrt(sE**2 + dVV**2 + 4 * dII**2)


# ---------------------------------------------------------------- astigmatism coordinates
def polar_to_cart(A_nm, ang_deg):
    """(A1, axis) -> (Ax, Ay) = A1 (cos 2theta, sin 2theta). Smooth through A1 = 0; no angle wrapping."""
    t = np.deg2rad(ang_deg)
    return A_nm * np.cos(2 * t), A_nm * np.sin(2 * t)


def cart_to_polar(Ax, Ay):
    """(Ax, Ay) -> (A1 >= 0, axis in [0, 180) deg)."""
    A = np.hypot(Ax, Ay)
    ang = np.rad2deg(0.5 * np.arctan2(Ay, Ax)) % 180.0
    return A, ang


def angle_diff_deg(a, b, period=180.0):
    """Signed smallest difference a - b modulo period, in (-period/2, period/2]."""
    return (np.asarray(a) - np.asarray(b) + period / 2) % period - period / 2


# ---------------------------------------------------------------- aberration function
def chi_cart(k2, phi, lam, df_nm, Ax_nm, Ay_nm, Cs_A):
    """chi (rad) with Cartesian astigmatism: A1 cos 2(phi - phiA) = Ax cos 2phi + Ay sin 2phi."""
    eff = df_nm * 10.0 + Ax_nm * 10.0 * np.cos(2 * phi) + Ay_nm * 10.0 * np.sin(2 * phi)
    return np.pi * lam * k2 * eff + 0.5 * np.pi * Cs_A * lam**3 * k2**2


def chi_polar(k2, phi, lam, df_nm, A_nm, ang_deg, Cs_A):
    Ax, Ay = polar_to_cart(A_nm, ang_deg)
    return chi_cart(k2, phi, lam, df_nm, Ax, Ay, Cs_A)


def envelope_temporal(k2, lam, Delta_A):
    return np.exp(-0.5 * np.pi**2 * lam**2 * Delta_A**2 * k2**2)


def envelope_spatial(k, lam, df_nm, Cs_A, alpha_rad):
    g = df_nm * 10.0 * lam * k + Cs_A * lam**3 * k**3
    return np.exp(-((np.pi * alpha_rad / lam) ** 2) * g * g)


def scherzer_defocus_nm(Cs_mm=1.2, kV=200.0):
    lam = wavelength_A(kV)
    return -np.sqrt(4 / 3 * Cs_mm * 1e7 * lam) / 10


def first_zero_k(df_nm, Cs_mm=1.2, kV=200.0):
    """Smallest k > 0 (1/Å) with chi = -pi (underfocus) or +pi, isotropic; nan if none below 1/Å."""
    lam, Cs = wavelength_A(kV), Cs_mm * 1e7
    k = np.linspace(1e-4, 1.0, 20000)
    c = np.pi * lam * k**2 * df_nm * 10 + 0.5 * np.pi * Cs * lam**3 * k**4
    i = np.nonzero(np.abs(c) >= np.pi)[0]
    return k[i[0]] if len(i) else np.nan
