"""Blind diffraction analysis, Version 2: specimen (au / si / sto) and cubic lattice parameter with uncertainty.

Only the detector calibration k_per_px and crystallography are used (no simulation). Pipeline:
 1. centre from centrosymmetry (autoconvolution peak, as V1), refined by the Friedel pairs' mean midpoint
 2. Bragg spots: Poisson-significant local maxima; sub-pixel position by a 2D Gaussian + planar-background least-squares
    fit in a window; spots whose window is cut by the detector edge are REJECTED (V1 failure diff-015/016: truncated
    spots pull the centroid towards the centre, biasing a upwards)
 3. Friedel pairs (g, -g) -> |g| = half the pair separation (centre-independent)
 4. for each candidate structure (fcc Au, diamond Si, primitive-cubic SrTiO3) and lattice parameter a within a physical
    prior range (literature +-3 %, covering thermal expansion up to ~1000 K): score = log-evidence of indexed spots
    MINUS a penalty for allowed low-order reflections that fall on the detector but are absent (V1 failure diff-009:
    the primitive-cubic list contains every fcc ring, so sto at a ~ 4.05 'explained' gold spots)
 5. a: robust weighted least squares over indexed spots (Huber), 1-sigma from the weighted scatter (t-corrected);
    class probabilities: softmax of the scores with a temperature calibrated on independent validation patterns.
"""
import numpy as np
from scipy.ndimage import maximum_filter, median_filter, uniform_filter
from scipy.optimize import least_squares

LIT = {"au": 4.078, "si": 5.431, "sto": 3.905}   # literature (room temperature), Å: priors only
KIND = {"au": "fcc", "si": "diamond", "sto": "sc"}
PRIOR_SPAN = 0.03


def allowed(kind, nmax=60):
    """Allowed N = h^2+k^2+l^2 with multiplicity, by extinction rules."""
    out = {}
    r = range(-8, 9)
    for h in r:
        for k in r:
            for l in r:
                N = h * h + k * k + l * l
                if N == 0 or N > nmax:
                    continue
                if kind in ("fcc", "diamond"):
                    if len({h % 2, k % 2, l % 2}) != 1:
                        continue
                    if kind == "diamond" and h % 2 == 0 and (h + k + l) % 4 == 2:
                        continue
                out[N] = out.get(N, 0) + 1
    return np.array(sorted(out), float)


NS = {sp: allowed(KIND[sp]) for sp in LIT}


# ------------------------------------------------------------------ detector rendering (validation only)
def render_detector(I, dk, kpp, W=256, scale=1.0):
    """TEM-view's resampleDiff: bilinear sampling of the internal intensity at k = (x - W/2 + 0.5) * kpp * scale."""
    I = np.asarray(I, float)
    n = I.shape[0]
    f = (np.arange(W) - W / 2 + 0.5) * kpp * scale / dk + n / 2
    x0 = np.floor(f).astype(int); a = f - x0
    ok = (x0 >= 0) & (x0 < n - 1); x0 = np.clip(x0, 0, n - 2)
    X0, Y0 = np.meshgrid(x0, x0); AX, AY = np.meshgrid(a, a)
    v = (I[Y0, X0] * (1 - AX) + I[Y0, X0 + 1] * AX) * (1 - AY) + (I[Y0 + 1, X0] * (1 - AX) + I[Y0 + 1, X0 + 1] * AX) * AY
    return np.where(ok[None, :] & ok[:, None], v, 0.0)


def kpp_for(L_mm, lam_A, W=256):
    """TEM-view's detector calibration: 44 mm detector over W pixels, camera length L (mm)."""
    return 44.0 / (L_mm * lam_A) / W


# ------------------------------------------------------------------ 1. centre
def find_center(P):
    L = np.log1p(np.clip(P, 0, None) / max(P.mean(), 1e-30))
    L = L - L.mean()
    F = np.fft.fft2(L)
    c = np.fft.fftshift(np.real(np.fft.ifft2(F * F)))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    def para(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    di = para(c[i - 1, j], c[i, j], c[(i + 1) % c.shape[0], j]); dj = para(c[i, j - 1], c[i, j], c[i, (j + 1) % c.shape[1]])
    n0, n1 = P.shape
    return np.array([((i + di) + n0 / 2) / 2, ((j + dj) + n1 / 2) / 2])


# ------------------------------------------------------------------ 2. spots
def _gauss_fit(P, y, x, half):
    """2D isotropic Gaussian + plane fitted to the window; returns (row, col, amplitude, sigma, ok)."""
    y0, y1, x0, x1 = y - half, y + half + 1, x - half, x + half + 1
    w = P[y0:y1, x0:x1]
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
    b0 = np.percentile(w, 20)
    p0 = [w.max() - b0, float(y), float(x), 1.5, b0, 0.0, 0.0]
    def res(p):
        A, cy, cx, s, b, by, bx = p
        m = A * np.exp(-((gy - cy) ** 2 + (gx - cx) ** 2) / (2 * s * s)) + b + by * (gy - y) + bx * (gx - x)
        return ((m - w) / np.sqrt(np.maximum(m, 1.0))).ravel()
    try:
        r = least_squares(res, p0, bounds=([0, y - 2, x - 2, 0.5, -np.inf, -np.inf, -np.inf], [np.inf, y + 2, x + 2, half, np.inf, np.inf, np.inf]),
                          max_nfev=200)
        A, cy, cx, s = r.x[:4]
        return cy, cx, A, s, r.success
    except Exception:
        return float(y), float(x), 0.0, 0.0, False


def find_spots(P, center, rmin=8, nmax=150, z_min=7.0, rel_min=0.25, half=4, edge_sigma=2.5):
    P = np.clip(np.asarray(P, float), 0, None)
    Ps = uniform_filter(P, 3)
    b = median_filter(Ps, size=15)
    ex = Ps - b
    counts = np.allclose(P, np.round(P))
    z = ex / np.sqrt((b + 1.0) / 9.0) if counts else np.full_like(ex, np.inf)
    rel = ex / (b + 1e-6 * Ps.max())
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    H, W = P.shape
    inside = (yy >= half) & (xx >= half) & (yy < H - half) & (xx < W - half)
    pk = (Ps == maximum_filter(Ps, size=5)) & (z > z_min) & (rel > rel_min) & (r > rmin) & inside
    ys, xs = np.nonzero(pk)
    order = np.argsort(-np.minimum(z[ys, xs], 1e6) * rel[ys, xs])[:nmax]
    spots = []
    for y, x in zip(ys[order], xs[order]):
        cy, cx, A, s, ok = _gauss_fit(P, y, x, half)
        if not ok or A <= 0:
            continue
        # reject spots whose profile is cut by the detector edge (edge_sigma widths must fit)
        m = edge_sigma * s
        if cy < m or cx < m or cy > H - 1 - m or cx > W - 1 - m:
            continue
        snr = min(float(z[y, x]), 1e3) if counts else 30.0 * min(float(rel[y, x]), 10.0)
        spots.append((cy, cx, snr, s))
    return np.array(spots).reshape(-1, 4)


# ------------------------------------------------------------------ 3. Friedel pairs
def friedel(spots, center, kpp, tol_px=1.5):
    v = spots[:, :2] - np.asarray(center)[None, :]
    out, used, mids = [], set(), []
    for i in range(len(v)):
        if i in used:
            continue
        d = np.hypot(*(v + v[i]).T)
        d[i] = np.inf
        j = int(np.argmin(d)) if len(d) > 1 else i
        if len(d) > 1 and d[j] < tol_px and j not in used:
            used |= {i, j}
            out.append((0.5 * np.hypot(*(v[i] - v[j])) * kpp, spots[i, 2] + spots[j, 2], 2, *(0.5 * (v[i] - v[j]) * kpp)))
            mids.append(0.5 * (spots[i, :2] + spots[j, :2]))
        else:
            used.add(i)
            out.append((np.hypot(*v[i]) * kpp, spots[i, 2], 1, *(v[i] * kpp)))
    return np.array(out).reshape(-1, 5), (np.mean(mids, axis=0) if mids else None)


# ------------------------------------------------------------------ 4. ring profile and specimen scoring
# Strong kinematic reflections (penalised when absent), by structure factor (documented in docs/diffraction.md):
#   fcc Au: every allowed reflection has F = 4 f_Au.
#   diamond Si: 111, 311 (|F|^2 = 32 f^2), 220, 400 (64 f^2); 200 and 222 are kinematically forbidden (they can appear
#     by double diffraction, so they are 'optional': counted if present, never penalised).
#   SrTiO3 (Sr 0, Ti body centre, O face centres): two-odd-index (110, 211, 310) F = fSr + fTi - fO and all-even
#     (200, 220, 222) F = fSr + fTi + 3 fO are strong; all-odd (111, 311) F = fSr - fTi + 3 fO medium; one-odd
#     (100, 210, 221/300) F = fSr - fTi - fO weak -> optional.
STRONG = {"au": [3, 4, 8, 11, 12, 16, 19, 20], "si": [3, 8, 11, 16, 19, 24], "sto": [2, 3, 4, 6, 8, 10, 11, 12]}
OPTIONAL = {"au": [], "si": [4, 12], "sto": [1, 5, 9]}


def radial_excess(P, center, kpp, dr=0.5):
    """Azimuthal-median background b(r), the excess X = P - b(r) and a ring z-profile on bins of dr pixels.
    Partial rings (cut by the detector edge) use only the pixels that exist."""
    H, W = P.shape
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    nb = int(r.max() / dr) + 1
    idx = (r / dr).astype(int)
    order = np.argsort(idx.ravel(), kind="stable")
    bounds = np.searchsorted(idx.ravel()[order], np.arange(nb + 1))
    flatP = P.ravel()[order]
    med = np.full(nb, np.nan); cnt = np.zeros(nb)
    for i in range(nb):
        v = flatP[bounds[i]:bounds[i + 1]]
        if v.size:
            med[i] = np.median(v); cnt[i] = v.size
    good = np.isfinite(med)
    rc = (np.arange(nb) + 0.5) * dr
    med = np.interp(rc, rc[good], med[good])
    # smooth the background over ~3 px so that broad rings are not absorbed into it
    from scipy.ndimage import median_filter as mf1
    bg = mf1(med, size=max(3, int(9 / dr)), mode="nearest")
    X = P - np.interp(r, rc, bg)
    flatX = X.ravel()[order]
    z = np.zeros(nb)
    for i in range(nb):
        v = flatX[bounds[i]:bounds[i + 1]]
        if v.size > 8:
            s = 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12
            z[i] = v.mean() / (s / np.sqrt(v.size))
    return X, rc * kpp, z, cnt


def ring_scores(k, z, kmax, smooth_px=1.5, cap=25.0, n_a=1201):
    """Stouffer-combined z of each candidate's strong rings that lie on the detector; best a per candidate."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    zz = maximum_filter1d(gaussian_filter1d(z, smooth_px), size=3)
    out = {}
    for sp in LIT:
        best = (-np.inf, LIT[sp])
        for a in LIT[sp] * np.linspace(1 - PRIOR_SPAN, 1 + PRIOR_SPAN, n_a):
            ks = np.sqrt(np.array(STRONG[sp], float)) / a
            ks = ks[(ks < kmax) & (ks > k[3])]
            if len(ks) == 0:
                continue
            v = np.clip(np.interp(ks, k, zz), -5, cap)
            sc = v.sum() / np.sqrt(len(ks))
            if sc > best[0]:
                best = (sc, a)
        out[sp] = best
    return out


# ------------------------------------------------------------------ 5. lattice parameter from indexed spots
def fit_a(gs, sp, a0, rel_tol=0.012, Ns=None):
    Ns = np.array(sorted(set(STRONG[sp]) | set(OPTIONAL[sp])), float) if Ns is None else Ns
    a, hw = a0, None
    for _ in range(3):
        gN = np.sqrt(Ns) / a
        j = np.abs(gs[:, 0][:, None] - gN[None, :]).argmin(axis=1)
        ok = np.abs(gs[:, 0] / gN[j] - 1) < rel_tol
        if ok.sum() == 0:
            return a0, np.nan, 0
        ai = np.sqrt(Ns[j[ok]]) / gs[ok, 0]
        w = gs[ok, 1] * gs[ok, 2] * gs[ok, 0] ** 2
        hw = np.ones_like(ai)
        for _ in range(8):   # Huber M-estimate
            a = float((w * hw * ai).sum() / (w * hw).sum())
            res = ai - a
            sc = 1.4826 * np.median(np.abs(res)) + 1e-5
            hw = np.minimum(1.0, 1.5 * sc / np.maximum(np.abs(res), 1e-12))
        rel_tol = min(rel_tol, max(0.004, 4 * sc / a))
    ww = w * hw
    n_eff = ww.sum() ** 2 / (ww**2).sum()
    var = (ww * (ai - a) ** 2).sum() / ww.sum()
    sig = float(np.sqrt(var / max(n_eff - 1, 1)) * (1 + 1.0 / max(n_eff - 1, 1))) if n_eff > 1.5 else np.nan
    return a, sig, int(ok.sum())


def bragg_spots(X, P, center, kpp, sp, a, half=4, rel_band=0.03, nmax=80):
    """Local maxima of the background-subtracted pattern near the candidate's rings, Gaussian-fitted on X (additive
    background already removed); spots whose fitted profile is cut by the detector edge are rejected."""
    H, W = X.shape
    Ns = np.array(sorted(set(STRONG[sp]) | set(OPTIONAL[sp])), float)
    rN = np.sqrt(Ns) / a / kpp
    yy, xx = np.indices(X.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    near = np.min(np.abs(r[..., None] / rN[None, None, :] - 1), axis=-1) < rel_band
    Xs = uniform_filter(X, 3)
    inside = (yy >= half) & (xx >= half) & (yy < H - half) & (xx < W - half)
    pk = (Xs == maximum_filter(Xs, size=2 * half + 1)) & near & inside & (Xs > 0)
    ys, xs = np.nonzero(pk)
    if len(ys) == 0:
        return np.zeros((0, 4))
    # significance against the ring-wise robust spread of X
    sig = np.array([1.4826 * np.median(np.abs(X[np.abs(r - r[y, x]) < 1.0])) + 1e-12 for y, x in zip(ys, xs)])
    z = Xs[ys, xs] / (sig / 3.0)
    keep = z > 6
    ys, xs, z = ys[keep], xs[keep], z[keep]
    order = np.argsort(-z)[:nmax]
    out = []
    for y, x, zz in zip(ys[order], xs[order], z[order]):
        y0, y1, x0, x1 = y - half, y + half + 1, x - half, x + half + 1
        w = X[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
        def res(p):
            A, cy, cx, s, b = p
            return (A * np.exp(-((gy - cy) ** 2 + (gx - cx) ** 2) / (2 * s * s)) + b - w).ravel()
        try:
            rr = least_squares(res, [max(w.max(), 1e-9), y, x, 1.5, 0.0],
                               bounds=([0, y - 2, x - 2, 0.4, -np.inf], [np.inf, y + 2, x + 2, 2.5 * half, np.inf]), max_nfev=100)
        except Exception:
            continue
        A, cy, cx, s, _ = rr.x
        m = 2.0 * s
        if cy < m or cx < m or cy > H - 1 - m or cx > W - 1 - m:
            continue
        out.append((cy, cx, float(min(zz, 1e3)), s))
    return np.array(out).reshape(-1, 4)


# ------------------------------------------------------------------ V1-style spot classifier (kept as the primary)
def spots_v1(P, center, rmin=8, nmax=120, win=3, z_min=8.0, rel_min=0.3):
    P = np.clip(np.asarray(P, float), 0, None)
    Ps = uniform_filter(P, 3)
    b = median_filter(Ps, size=15)
    ex = Ps - b
    counts = np.allclose(P, np.round(P))
    z = ex / np.sqrt((b + 1.0) / 9.0) if counts else np.full_like(ex, np.inf)
    rel = ex / (b + 1e-6 * Ps.max())
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    pk = (Ps == maximum_filter(Ps, size=5)) & (z > z_min) & (rel > rel_min) & (r > rmin) & (yy > win) & (xx > win) & \
         (yy < P.shape[0] - win - 1) & (xx < P.shape[1] - win - 1)
    ys, xs = np.nonzero(pk)
    order = np.argsort(-np.minimum(z[ys, xs], 1e6) * rel[ys, xs])[:nmax]
    out = []
    for y, x in zip(ys[order], xs[order]):
        y0, y1, x0, x1 = y - win, y + win + 1, x - win, x + win + 1
        w = np.clip(P[y0:y1, x0:x1] - b[y0:y1, x0:x1], 0, None)
        if w.sum() <= 0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        snr = min(float(z[y, x]), 1e3) if counts else 30.0 * min(float(rel[y, x]), 10.0)
        out.append(((gy * w).sum() / w.sum(), (gx * w).sum() / w.sum(), snr, 1.0))
    return np.array(out).reshape(-1, 4)


NS_ALL = {sp: allowed(KIND[sp]) for sp in LIT}


def explained(gs, sp, rel_tol=0.004, span=PRIOR_SPAN, n_a=801):
    Ns = NS_ALL[sp]
    best = (0.0, LIT[sp])
    for a in LIT[sp] * np.linspace(1 - span, 1 + span, n_a):
        gN = np.sqrt(Ns) / a
        j = np.abs(gs[:, 0][:, None] - gN[None, :]).argmin(axis=1)
        ok = np.abs(gs[:, 0] / gN[j] - 1) < rel_tol
        wsum = float((gs[ok, 1] * gs[ok, 2]).sum())
        if wsum > best[0]:
            best = (wsum, a)
    return best


# Extinction-rule diagnostics on BRAGG SPOTS (not on the ring profile, which amorphous halos - SiO2 at ~0.24 1/A,
# carbon - and diffuse scattering can fool). A candidate must show spots on at least one ring of each MUST group that
# lies on the detector:
#   sto (primitive cubic): the 110 ring (N=2, F = fSr + fTi - fO, strong, present in the [001], [110], [111] zones);
#     fcc/diamond lattices forbid N=2 at ANY order of scattering (lattice extinction), so gold or silicon spots can never
#     fake it - this removes V1's diff-009 confusion (sc at a ~ 4.05 'explaining' gold 111/200 spots).
#   au (fcc): 111 or 200;  si (diamond): 111 or 220.
MUST = {"sto": [[2]], "au": [[3, 4]], "si": [[3, 8]]}
MUST_THR = 0.0   # minimum share of a candidate's indexed spot weight on each required ring (calibrated: results/calibration)


def _z_at(k, z, kq, tol):
    m = np.abs(k - kq) < tol
    return float(z[m].max()) if m.any() else np.nan


_CAL = None


def _calibration():
    global _CAL
    if _CAL is None:
        import json
        from . import config
        p = config.RESULTS / "calibration" / "diff_calibration.json"
        _CAL = json.loads(p.read_text()) if p.exists() else {}
    return _CAL


def analyze(P, kpp, temp=None, must_thr=None):
    must_thr = MUST_THR if must_thr is None else must_thr
    """Specimen + lattice parameter. Primary: V1 spot classifier (explained spot weight). Extinction-rule veto:
    a candidate is rejected when a ring it requires is absent or a ring it forbids is strongly present (ring z-profile).
    Lattice parameter: see LATTICE_ESTIMATOR (chosen on the independent calibration patterns)."""
    P = np.clip(np.asarray(P, float), 0, None)
    H, W = P.shape
    c = find_center(P)
    sp1 = spots_v1(P, c)
    gs1, mid = friedel(sp1, c, kpp)
    if mid is not None and np.hypot(*(mid - c)) < 1.0:
        c = mid
    X, k, z, cnt = radial_excess(P, c, kpp)
    rc = k / kpp
    cover = cnt / np.maximum(2 * np.pi * rc * 0.5, 1)
    kcov = float(k[np.nonzero(cover > 0.2)[0].max()])
    names = list(LIT)
    ev = {sp: explained(gs1, sp) if len(gs1) else (0.0, LIT[sp]) for sp in names}
    tot = float((gs1[:, 1] * gs1[:, 2]).sum()) if len(gs1) else 1.0
    veto, must_frac = {}, {}
    for sp in names:
        a = ev[sp][1]
        reasons, fr = [], 1.0
        w_sp = max(ev[sp][0], 1e-12)
        for group in MUST[sp]:
            ks = [np.sqrt(N) / a for N in group if np.sqrt(N) / a < kcov]
            if not ks:
                continue
            wr = max(float((gs1[np.abs(gs1[:, 0] / kq - 1) < 0.006, 1] * gs1[np.abs(gs1[:, 0] / kq - 1) < 0.006, 2]).sum())
                     for kq in ks) if len(gs1) else 0.0
            fr = min(fr, wr / w_sp)
            if wr / w_sp < must_thr:
                reasons.append("required ring(s) N=" + "/".join(str(N) for N in group) + f" carry {100 * wr / w_sp:.0f}% of the indexed spot weight")
        veto[sp] = "; ".join(reasons)
        must_frac[sp] = fr
    s = np.array([ev[sp][0] / tot for sp in names])
    allowed_c = [i for i, sp in enumerate(names) if not veto[sp]]
    cand = allowed_c if allowed_c else list(range(len(names)))
    s_eff = np.where(np.isin(np.arange(len(names)), cand), s, -np.inf)
    T = temp or 0.08
    p = np.exp((s_eff - np.max(s_eff)) / T); p /= p.sum()
    best = names[int(np.argmax(s_eff))]
    a0 = ev[best][1]
    spots = bragg_spots(X, P, c, kpp, best, a0)
    gs, _ = friedel(spots, c, kpp) if len(spots) else (np.zeros((0, 5)), None)
    # alternative lattice estimate: V1-style centroids of the classifier's spots, all allowed reflections
    a_v1, sig_v1, n_v1 = fit_a(gs1, best, a0, rel_tol=0.004, Ns=NS_ALL[best]) if len(gs1) else (a0, np.nan, 0)
    a_g, sig_g, n_g = fit_a(gs, best, a0) if len(gs) else (a0, np.nan, 0)   # Gaussian-fit estimator (ablation)
    rs = ring_scores(k, z, min(kcov, float(np.hypot(H, W) / 2 * kpp)))
    # LATTICE_ESTIMATOR: V1-style centroid least squares (lowest error on the independent calibration patterns, see
    # results/diff_estimators.json), minus the per-specimen bias and with sigma x kappa calibrated on the CAL split.
    cal = _calibration()
    b = cal.get("bias_A", {}).get(best, 0.0)
    kap = cal.get("kappa", {}).get(best, 1.0)
    a, sig, n_idx = (a_v1 - b, sig_v1 * kap, n_v1) if n_v1 > 0 else (a_g, sig_g, n_g)
    out = dict(specimen=best, a_A=a, sigma_a=sig, a_raw=float(a_v1), a_gauss=float(a_g), n_indexed=n_idx, n_spots=int(len(spots)),
               n_pairs=int((gs[:, 2] == 2).sum()) if len(gs) else 0, prob=float(p.max()), a_spots_v1=float(a0),
               a_profile=float(rs[best][1]), a_v1ls=float(a_v1), sigma_v1ls=float(sig_v1), n_v1ls=int(n_v1), explained=float(s[names.index(best)]), center_row=float(c[0]), center_col=float(c[1]),
               **{f"p_{sp}": float(pi) for sp, pi in zip(names, p)}, **{f"veto_{sp}": veto[sp] for sp in names}, **{f"mustfrac_{sp}": must_frac[sp] for sp in names},
               **{f"expl_{sp}": float(ev[sp][0] / tot) for sp in names}, **{f"aev_{sp}": float(ev[sp][1]) for sp in names})
    flags = []
    if p.max() < 0.9:
        flags.append("ambiguous specimen")
    if veto[best]:
        flags.append("all candidates vetoed: " + veto[best])
    if n_idx < 3:
        flags.append("few indexed spots")
        if n_idx == 0:
            out["a_A"] = a0
    if not np.isfinite(sig) or sig > 0.01:
        flags.append("lattice parameter poorly determined")
    out["flag"] = "; ".join(flags)
    return out


def profile_fit_a(P, center, kpp, sp, a0, dr=0.5, n_rings=3):
    """Lattice parameter from the azimuthally averaged, background-subtracted intensity (partial rings allowed):
    model = sum_N A_N exp(-(k - sqrt(N)/a)^2 / 2w^2) + b0 + b1 (k - k0), over the lowest n_rings strong rings on the
    detector; returns (a, sigma_a). Suited to polycrystalline gold, where single spots are weak but rings are many."""
    P = np.asarray(P, float)
    H, W = P.shape
    X, k, z, cnt = radial_excess(P, center, kpp, dr)
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    idx = (r / dr).astype(int).ravel()
    prof = np.bincount(idx, X.ravel(), minlength=len(k)) / np.maximum(np.bincount(idx, minlength=len(k)), 1)
    n_px = np.bincount(idx, minlength=len(k))
    kmax = k[np.nonzero(n_px > 0.2 * 2 * np.pi * (np.arange(len(k)) + 0.5) * dr * dr)[0].max()]
    Ns = [N for N in STRONG[sp] if np.sqrt(N) / a0 < kmax - 0.02][:n_rings]
    if not Ns:
        return np.nan, np.nan
    k0 = np.sqrt(Ns[0]) / a0
    sel = (k > k0 - 0.06) & (k < np.sqrt(Ns[-1]) / a0 + 0.06) & (n_px > 0)
    kk, yy_, ww = k[sel], prof[sel], np.sqrt(n_px[sel])
    def model(p):
        a, w, b0, b1 = p[:4]
        m = b0 + b1 * (kk - k0)
        for i, N in enumerate(Ns):
            m = m + p[4 + i] * np.exp(-(kk - np.sqrt(N) / a) ** 2 / (2 * w * w))
        return m
    amp0 = [max(float(np.interp(np.sqrt(N) / a0, kk, yy_)), 1e-9) for N in Ns]
    p0 = [a0, 0.01, 0.0, 0.0] + amp0
    lo = [a0 * 0.98, 0.002, -np.inf, -np.inf] + [0] * len(Ns)
    hi = [a0 * 1.02, 0.05, np.inf, np.inf] + [np.inf] * len(Ns)
    try:
        r_ = least_squares(lambda p: (model(p) - yy_) * ww, p0, bounds=(lo, hi), x_scale="jac")
    except Exception:
        return np.nan, np.nan
    J = r_.jac
    dof = max(len(kk) - len(p0), 1)
    s2 = float(r_.fun @ r_.fun) / dof
    try:
        C = np.linalg.inv(J.T @ J) * s2
        sa = float(np.sqrt(C[0, 0]))
    except np.linalg.LinAlgError:
        sa = np.nan
    return float(r_.x[0]), sa
