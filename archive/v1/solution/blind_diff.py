"""Blind diffraction analysis: specimen (au, si, sto) and cubic lattice parameter from one pattern.

No simulation is used: only the calibration k_per_px and crystallography.
1. Pattern centre from centrosymmetry (cross-correlation of log I with its 180-degree rotation).
2. Bragg spots: local maxima of the background-subtracted log pattern, sub-pixel centroids, |g| = r * k_per_px.
   Friedel pairs (g, -g) are averaged, which cancels any residual centre error to first order.
3. Indexing: each candidate structure has allowed reflections |g| = sqrt(N)/a (fcc: h,k,l unmixed; diamond: fcc
   minus h+k+l = 4n+2; primitive perovskite: all N). For each candidate, a is scanned around its literature value;
   a spot is explained when sqrt(N)/|g| is within tolerance. The specimen explaining the most spot weight wins;
   a is then the weighted least-squares fit over its indexed spots.
"""
import numpy as np
from scipy.ndimage import maximum_filter, median_filter, map_coordinates

LIT = {"au": 4.078, "si": 5.431, "sto": 3.905}  # Å, literature (room temperature)


def allowed_N(kind, nmax=80):
    out = set()
    r = range(-9, 10)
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
                out.add(N)
    return np.array(sorted(out), float)


KIND = {"au": "fcc", "si": "diamond", "sto": "sc"}
NS = {sp: allowed_N(KIND[sp]) for sp in LIT}


def find_center(P):
    """Centre of a centrosymmetric pattern: L * L (convolution) peaks at 2c (mod n)."""
    L = np.log1p(np.clip(P, 0, None) / max(P.mean(), 1e-30))
    L = L - L.mean()
    F = np.fft.fft2(L)
    c = np.fft.fftshift(np.real(np.fft.ifft2(F * F)))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    def para(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    di = para(c[i - 1, j], c[i, j], c[i + 1, j]); dj = para(c[i, j - 1], c[i, j], c[i, j + 1])
    n0, n1 = P.shape
    return ((i + di) + n0 / 2) / 2, ((j + dj) + n1 / 2) / 2  # (row, col), assumes the centre is near n/2


def find_spots(P, center, rmin=8, nmax=120, win=3, z_min=8.0, rel_min=0.3):
    """Local maxima that are significant (Poisson, if the data are counts) and stand out from the background."""
    from scipy.ndimage import uniform_filter
    P = np.clip(np.asarray(P, float), 0, None)
    Ps = uniform_filter(P, 3)
    b = median_filter(Ps, size=15)
    ex = Ps - b
    counts = np.allclose(P, np.round(P))  # Poisson counts vs. noise-free intensities
    z = ex / np.sqrt((b + 1.0) / 9.0) if counts else np.full_like(ex, np.inf)
    rel = ex / (b + 1e-6 * Ps.max())
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    pk = (Ps == maximum_filter(Ps, size=5)) & (z > z_min) & (rel > rel_min) & (r > rmin) & (yy > win) & (xx > win) & (yy < P.shape[0] - win - 1) & (xx < P.shape[1] - win - 1)
    ys, xs = np.nonzero(pk)
    order = np.argsort(-np.minimum(z[ys, xs], 1e6) * rel[ys, xs])[:nmax]
    spots = []
    for y, x in zip(ys[order], xs[order]):
        y0, y1, x0, x1 = y - win, y + win + 1, x - win, x + win + 1
        w = np.clip(P[y0:y1, x0:x1] - b[y0:y1, x0:x1], 0, None)
        if w.sum() <= 0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        snr = min(float(z[y, x]), 1e3) if counts else 30.0 * min(float(rel[y, x]), 10.0)
        spots.append(((gy * w).sum() / w.sum(), (gx * w).sum() / w.sum(), snr))
    return np.array(spots).reshape(-1, 3)


def friedel_g(spots, center, kpp, tol_px=1.5):
    """|g| per spot; spots with a Friedel mate get the pair's mean |g| (centre error cancels)."""
    v = spots[:, :2] - np.asarray(center)[None, :]
    out, used = [], set()
    for i in range(len(v)):
        if i in used:
            continue
        d = np.hypot(*(v + v[i]).T)
        d[i] = np.inf
        j = int(np.argmin(d))
        if d[j] < tol_px and j not in used:
            used |= {i, j}
            g = 0.5 * (np.hypot(*(v[i] - v[j])))  # half the pair separation
            out.append((g * kpp, spots[i, 2] + spots[j, 2], 2))
        else:
            used.add(i)
            out.append((np.hypot(*v[i]) * kpp, spots[i, 2], 1))
    return np.array(out).reshape(-1, 3)


def index(gs, sp, rel_tol=0.004, span=0.04):
    """Scan a around the literature value; return (explained weight, a_fit, n_indexed)."""
    Ns = NS[sp]
    best = (0, LIT[sp], 0, None)
    for a in LIT[sp] * np.linspace(1 - span, 1 + span, 801):
        gN = np.sqrt(Ns) / a
        j = np.abs(gs[:, 0][:, None] - gN[None, :]).argmin(axis=1)
        rel = np.abs(gs[:, 0] / gN[j] - 1)
        ok = rel < rel_tol
        wsum = (gs[ok, 1] * gs[ok, 2]).sum()
        if wsum > best[0]:
            best = (wsum, a, int(ok.sum()), j)
    wsum, a, n, j = best
    if j is None:
        return 0.0, np.nan, 0
    # refine: weighted LS of a = sqrt(N)/|g| over indexed spots, iterate assignment
    for _ in range(3):
        gN = np.sqrt(Ns) / a
        j = np.abs(gs[:, 0][:, None] - gN[None, :]).argmin(axis=1)
        ok = np.abs(gs[:, 0] / gN[j] - 1) < rel_tol
        if not ok.any():
            break
        ai = np.sqrt(Ns[j[ok]]) / gs[ok, 0]
        # weight: SNR x |g|^2 (relative precision of |g| improves with radius), Friedel pairs x2
        w = gs[ok, 1] * gs[ok, 2] * gs[ok, 0] ** 2
        a = float((w * ai).sum() / w.sum())
    return float(wsum), a, int(ok.sum())


def analyze(P, kpp):
    P = np.asarray(P, float)
    c = find_center(P)
    spots = find_spots(P, c)
    gs = friedel_g(spots, c, kpp)
    res = {sp: index(gs, sp) for sp in LIT}
    tot = (gs[:, 1] * gs[:, 2]).sum() if len(gs) else 1.0
    best = max(res, key=lambda s: res[s][0])
    ranked = sorted((v[0] for v in res.values()), reverse=True)
    return dict(specimen=best, a_A=res[best][1], explained=res[best][0] / tot, n_indexed=res[best][2],
                n_spots=len(spots), runner_up=ranked[1] / max(ranked[0], 1e-12), center_row=c[0], center_col=c[1])
