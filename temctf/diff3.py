"""Diffraction analysis, Version 3: material identification by a normalised ring-mixture likelihood.

Why (V2 failure analysis, results/v3/diff/diagnosis.json): V2 scored each candidate by the share of spot weight that
falls on ANY of its allowed rings. A primitive-cubic SrTiO3 list (N = 1, 2, 3, 4, 5, 6, 8, ...) contains every fcc ring
(N = 3, 4, 8, 11, 12, ...) when a_STO ~ a_Au, so gold with a ~ 3.99-4.02 Å was explained equally well by SrTiO3, and a
denser ring list also 'explains' more random carbon speckle. All 185 V2 test errors were Au -> STO.

V3 model. Every detected spot (or Friedel pair) with reciprocal radius g is either a Bragg reflection of the candidate
or a false spot (carbon speckle, noise):
    p(g | material, a, pi) = pi * sum_N rho_N Normal(g; sqrt(N)/a, sigma_g) + (1 - pi) u(g)
  rho_N   expected share of spots on ring N: kinematic |F_N|^2 (structure-factor classes below) x multiplicity^gamma x
          ring visibility (fraction of the ring on the detector, outside the beam-stop radius), normalised to 1 over
          the visible rings. Because rho sums to 1, a candidate whose strong rings are visible but EMPTY loses
          probability density on the rings that do have spots - absent reflections count as evidence (an Occam factor
          with no threshold), visibility-aware by construction (an off-detector ring has rho = 0, so its absence costs
          nothing)
  u(g)    density of false spots, uniform in the detector plane: proportional to g x visibility(g)
  sigma_g sqrt((rel_tol g)^2 + (px_tol kpp)^2)
The evidence of each material integrates a (uniform over literature x (1 +- span)) and pi (uniform on [0, 1)); the
'no crystal' model has pi = 0. Class probabilities: softmax(log evidence / T) with T calibrated on the CAL split
(results/v3/diff/calibration.json); raw values are reported as 'p_raw_*' and are not called calibrated.
Spot weights: Friedel pair 1, single spot `w_single`, multiplied by min(1, snr / snr_ref).

Structure-factor classes (kinematic; electron scattering factors at s = 0, Å: Sr 7.5, Ti 5.5, O 2.0, Si 5.8, Au 10):
  fcc Au       every allowed N (all-odd or all-even h,k,l): 16 f^2
  diamond Si   111/311/331 class (all odd): 32 f^2; h+k+l = 4n (220, 400, 422, ...): 64 f^2; 200/222 (h+k+l = 4n+2,
               kinematically forbidden): eps_dd x 64 f^2 (double diffraction makes them appear in [110] zones)
  SrTiO3       all even: (Sr+Ti+3O)^2; two odd (110, 211, 310): (Sr+Ti-O)^2; all odd: (Sr-Ti+3O)^2; one odd (100, 210):
               (Sr-Ti-O)^2 -> 0 (practically absent)
A 'single-zone lattice' check (zone_check) adds evidence for zone-axis patterns: the two shortest non-collinear Friedel
vectors define a 2D lattice; for each material the kinematically strong reflections it predicts at lattice points
inside the detector are compared with the observed pattern (local excess z). Off by default; see the ablation.
"""
import numpy as np

from . import diffraction as D

LIT = D.LIT
FE = {"Sr": 7.5, "Ti": 5.5, "O": 2.0, "Si": 5.8, "Au": 10.0}


_trapz = getattr(np, "trapezoid", None) or np.trapz      # same trapezoid rule; numpy >= 2 renamed it


def _hkl(nmax=60):
    r = range(-8, 9)
    return [(h, k, l) for h in r for k in r for l in r if 0 < h * h + k * k + l * l <= nmax]


def ring_table(sp, eps_dd=0.15, nmax=60):
    """{N: (|F|^2 summed over the ring's reflections, multiplicity)} for one material (kinematic)."""
    out = {}
    for h, k, l in _hkl(nmax):
        N = h * h + k * k + l * l
        par = [x % 2 for x in (h, k, l)]
        if sp == "au":
            if len(set(par)) != 1:
                continue
            F2 = (4 * FE["Au"]) ** 2
        elif sp == "si":
            if len(set(par)) != 1:
                continue
            if all(p == 1 for p in par):
                F2 = 32 * FE["Si"] ** 2
            elif (h + k + l) % 4 == 0:
                F2 = 64 * FE["Si"] ** 2
            else:
                F2 = eps_dd * 64 * FE["Si"] ** 2
        elif sp == "sto":
            n_odd = sum(par)
            f = {0: FE["Sr"] + FE["Ti"] + 3 * FE["O"], 2: FE["Sr"] + FE["Ti"] - FE["O"],
                 3: FE["Sr"] - FE["Ti"] + 3 * FE["O"], 1: FE["Sr"] - FE["Ti"] - FE["O"]}[n_odd]
            F2 = f * f
        else:
            raise ValueError(sp)
        F2s, m = out.get(N, (0.0, 0))
        out[N] = (F2s + F2, m + 1)
    return {N: (F2s / m, m) for N, (F2s, m) in sorted(out.items())}


DEFAULTS = dict(gamma=0.5, rel_tol=0.004, px_tol=0.35, w_single=0.5, snr_ref=10.0, span=0.03, n_a=241, eps_dd=0.15,
                dw_B=0.0, temperature=1.0, zone_check=False, zone_weight=1.0,
                weight_mode="contrast", c0=4.0, c1=8.0, nmax=200, c0_fallback=4.0, profile_fallback=True)


class Tables:
    def __init__(self, gamma, eps_dd, dw_B):
        self.N, self.w = {}, {}
        for sp in LIT:
            t = ring_table(sp, eps_dd)
            N = np.array(list(t), float)
            F2 = np.array([v[0] for v in t.values()]); m = np.array([v[1] for v in t.values()], float)
            g = np.sqrt(N) / LIT[sp]
            w = F2 * m ** gamma * np.exp(-dw_B * (g / 2) ** 2 * 2)
            self.N[sp], self.w[sp] = N, w / w.max()


_TAB = {}


def tables(gamma, eps_dd, dw_B):
    k = (gamma, eps_dd, dw_B)
    if k not in _TAB:
        _TAB[k] = Tables(*k)
    return _TAB[k]


def visibility(center, shape, kpp, rmin_px=8.0, n_r=800, n_th=360):
    """-> (g grid, fraction of the ring of radius g that lies on the detector and outside rmin)."""
    H, W = shape
    rmax = float(np.hypot(max(center[0], H - center[0]), max(center[1], W - center[1])))
    r = np.linspace(0, rmax, n_r)
    th = np.linspace(0, 2 * np.pi, n_th, endpoint=False)
    y = center[0] + r[:, None] * np.sin(th)[None]
    x = center[1] + r[:, None] * np.cos(th)[None]
    on = ((y >= 0) & (y <= H - 1) & (x >= 0) & (x <= W - 1)).mean(1)
    on[r < rmin_px] = 0.0
    return r * kpp, on


def observations(gs, w_single, snr_ref):
    """gs: friedel() output rows (g, snr_sum, n_in_group, gx, gy) -> (g, weight)."""
    if len(gs) == 0:
        return np.zeros(0), np.zeros(0)
    g = gs[:, 0]
    snr = gs[:, 1] / gs[:, 2]
    w = np.where(gs[:, 2] >= 2, 1.0, w_single) * np.minimum(1.0, snr / snr_ref)
    return g, w


def log_evidence(g, w, vis_g, vis, kpp, p, tab):
    """Log evidence (up to a common constant) of each material and of 'no crystal'; MAP a per material."""
    gmax = vis_g[-1]
    # false-spot density: uniform in the plane -> proportional to g * visibility(g), normalised over |g|
    dens = vis_g * vis
    Z = _trapz(dens, vis_g)
    u = np.interp(g, vis_g, dens) / max(Z, 1e-30)
    u = np.maximum(u, 1e-12)
    pis = np.linspace(0.0, 0.98, 50)
    out = {"none": float((w * np.log(u)).sum())}
    a_map = {}
    for sp in LIT:
        a_grid = LIT[sp] * np.linspace(1 - p["span"], 1 + p["span"], p["n_a"])
        N, wN = tab.N[sp], tab.w[sp]
        gN = np.sqrt(N)[None, :] / a_grid[:, None]                         # (A, R)
        vN = np.interp(gN, vis_g, vis, right=0.0)
        rho = wN[None, :] * vN
        rho = rho / np.maximum(rho.sum(1, keepdims=True), 1e-30)
        sig = np.sqrt((p["rel_tol"] * gN) ** 2 + (p["px_tol"] * kpp) ** 2)    # (A, R)
        # crystal density at each observed g: (A, S)
        d = g[None, None, :] - gN[:, :, None]
        c = (rho[:, :, None] * np.exp(-0.5 * (d / sig[:, :, None]) ** 2) / (np.sqrt(2 * np.pi) * sig[:, :, None])).sum(1)
        # log-likelihood over pi grid: (A, P)
        L = (w[None, None, :] * np.log(pis[None, :, None] * c[:, None, :] + (1 - pis[None, :, None]) * u[None, None, :])).sum(-1)
        m = L.max()
        out[sp] = float(m + np.log(np.exp(L - m).mean()))
        ia = int(np.unravel_index(np.argmax(L), L.shape)[0])
        a_map[sp] = float(a_grid[ia])
    return out, a_map


def ring_contrast(P, center, spots, dr=1.0):
    """Speckle-relative contrast of each spot: smoothed peak value / azimuthal median of the smoothed pattern at the
    same radius. Carbon speckle and Poisson noise at a given radius share one intensity distribution; a Bragg spot is
    an outlier of it. Unlike a Poisson z-score this does not grow with dose, so high-dose speckle is not 'significant'."""
    from scipy.ndimage import uniform_filter
    Ps = uniform_filter(np.clip(P, 0, None), 3)
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    idx = (r / dr).astype(int)
    nb = idx.max() + 1
    order = np.argsort(idx.ravel(), kind="stable")
    bounds = np.searchsorted(idx.ravel()[order], np.arange(nb + 1))
    flat = Ps.ravel()[order]
    med = np.array([np.median(flat[bounds[i]:bounds[i + 1]]) if bounds[i + 1] > bounds[i] else np.nan for i in range(nb)])
    good = np.isfinite(med)
    med = np.interp(np.arange(nb), np.nonzero(good)[0], med[good])
    out = []
    for y, x in spots[:, :2]:
        iy, ix = int(round(y)), int(round(x))
        i = int(np.hypot(iy - center[0], ix - center[1]) / dr)
        out.append(Ps[iy, ix] / max(med[min(i, nb - 1)], 1e-12))
    return np.array(out)


def friedel_contrast(spots, contrast, center, kpp, tol_px=1.5):
    """friedel() with the spot contrast carried in column 1 (sum over the group) instead of the Poisson snr."""
    s2 = spots.copy()
    s2[:, 2] = contrast
    return D.friedel(s2, center, kpp, tol_px)


def analyze(P, kpp, opts=None, cal=None):
    """Material + lattice parameter. Output keys follow diffraction.analyze (V2), plus V3 diagnostics."""
    p = dict(DEFAULTS, **(opts or {}))
    P = np.clip(np.asarray(P, float), 0, None)
    H, W = P.shape
    c = D.find_center(P)
    sp1 = D.spots_v1(P, c, nmax=p["nmax"])
    gs1, mid = D.friedel(sp1, c, kpp)
    if mid is not None and np.hypot(*(mid - c)) < 1.0:
        c = mid
        gs1, _ = D.friedel(sp1, c, kpp)
    vis_g, vis = visibility(c, P.shape, kpp)
    source = "spots"
    if p["weight_mode"] == "contrast" and len(sp1):
        con = ring_contrast(P, c, sp1)
        gsc, _ = friedel_contrast(sp1, con, c, kpp)
        cmean = gsc[:, 1] / gsc[:, 2]

        def weights(c0):
            w_ = np.where(gsc[:, 2] >= 2, 1.0, p["w_single"]) * np.clip((cmean - c0) / p["c1"], 0.0, 1.0)
            return gsc[w_ > 0, 0], w_[w_ > 0]
        g, w = weights(p["c0"])
        if len(g) == 0 and 0 < p["c0_fallback"] < p["c0"]:
            # nothing above the strict speckle threshold: retry with the looser one (still observed spots only)
            g, w = weights(p["c0_fallback"])
            source = "spots (lower contrast threshold)"
    else:
        g, w = observations(gs1, p["w_single"], p["snr_ref"])
    tab = tables(p["gamma"], p["eps_dd"], p["dw_B"])
    if len(g):
        ev, a_map = log_evidence(g, w, vis_g, vis, kpp, p, tab)
    else:
        ev, a_map = {sp: 0.0 for sp in list(LIT) + ["none"]}, dict(LIT)
    if p["zone_check"] and len(gs1):
        zc = zone_check(P, c, kpp, gs1, a_map)
        for sp in LIT:
            ev[sp] += p["zone_weight"] * zc.get(sp, 0.0)
    names = list(LIT)
    T = (cal or {}).get("temperature", p["temperature"])
    s = np.array([ev[sp] for sp in names])
    p_raw = np.exp(s - s.max()); p_raw /= p_raw.sum()
    pc = np.exp((s - s.max()) / T); pc /= pc.sum()
    best = names[int(np.argmax(s))]
    if len(g) == 0:
        # No spot above the speckle at all: the spot likelihood is flat (all three materials tie). V2/early-V3 then
        # returned the first name ('au') - effectively "weak pattern => gold", a dataset artefact, not physics.
        # Instead: the radial ring profile of the observed pixels (V2's ring z-scores); flagged as undetermined.
        source = "none"
        if p["profile_fallback"]:
            X, kk, zz, cnt = D.radial_excess(P, c, kpp)
            cover = cnt / np.maximum(2 * np.pi * (kk / kpp) * 0.5, 1)
            kcov = float(kk[np.nonzero(cover > 0.2)[0].max()])
            rs = D.ring_scores(kk, zz, kcov)
            best = max(names, key=lambda sp: rs[sp][0])
            a_map = dict(a_map, **{sp: rs[sp][1] for sp in names})
            source = "radial profile (no spots)"
    crystal_lr = float(ev[best] - ev["none"])
    # lattice parameter: V2 centroid least squares over all allowed reflections, seeded by the MAP a
    a_v1, sig_v1, n_v1 = D.fit_a(gs1, best, a_map[best], rel_tol=0.004, Ns=D.NS_ALL[best]) if len(gs1) else (a_map[best], np.nan, 0)
    lat = (cal or {}).get("lattice", {}).get(best, {})
    b, kap = lat.get("bias_A", 0.0), lat.get("kappa", 1.0)
    if n_v1 > 0 and np.isfinite(sig_v1):
        a, sig = a_v1 - b, sig_v1 * kap
    else:
        # no indexed spot pair: the lattice comes from the ring likelihood (MAP); its uncertainty is the empirical
        # spread of such cases on the calibration split (sigma_fallback), not a model sigma
        a, sig = a_map[best], lat.get("sigma_fallback", np.nan)
    n_sig = int(np.sum(w >= 0.5)) if len(w) else 0
    n_obs = int(len(g))
    out = dict(specimen=best, a_A=float(a), sigma_a=float(sig), a_raw=float(a_v1), a_map=float(a_map[best]), n_indexed=int(n_v1),
               n_spots=int(len(sp1)), n_pairs=int((gs1[:, 2] == 2).sum()) if len(gs1) else 0, n_strong_obs=n_sig,
               prob=float(pc[names.index(best)]), crystal_lr=crystal_lr, material_source=source, n_obs=n_obs, center_row=float(c[0]), center_col=float(c[1]),
               **{f"p_{sp}": float(v) for sp, v in zip(names, pc)}, **{f"p_raw_{sp}": float(v) for sp, v in zip(names, p_raw)},
               **{f"logev_{sp}": float(ev[sp]) for sp in names + ["none"]}, **{f"amap_{sp}": float(a_map[sp]) for sp in names})
    out["quality"] = "none" if len(g) == 0 else quality_class(out, (cal or {}).get("quality_edges"))
    flags = []
    if len(g) == 0:
        flags.append("material undetermined from spots: " + source)
    elif out["prob"] < 0.9:
        flags.append("ambiguous specimen")
    if out["quality"] != "good":
        flags.append(f"{out['quality']} crystal signal (evidence ratio {crystal_lr:.1f})")
    if n_v1 < 3:
        flags.append("few indexed spots")
    if not np.isfinite(sig) or sig > 0.01:
        flags.append("lattice parameter poorly determined")
    out["flag"] = "; ".join(flags)
    return out


QUALITY_EDGES = (5.0, 20.0)   # uncalibrated defaults; calibrated edges come from results/v3/diff/calibration.json


def quality_class(r, edges=None):
    """Deployable quality from OBSERVED pixels only: the log evidence ratio of the best crystal vs 'no crystal'
    (spots explained by random positions). Edges are fitted on calibration patterns (scripts/v3_12_diff_calibrate.py)."""
    lo, hi = edges or QUALITY_EDGES
    lr = r["crystal_lr"]
    return "none" if lr < lo else ("weak" if lr < hi else "good")


# ------------------------------------------------------------------ optional: single-zone 2D lattice consistency
def contrast_map(P, center):
    """Pattern / azimuthal median at the same radius (smoothed 3x3)."""
    from scipy.ndimage import uniform_filter, maximum_filter
    Ps = uniform_filter(np.clip(P, 0, None), 3)
    yy, xx = np.indices(P.shape)
    idx = np.hypot(yy - center[0], xx - center[1]).astype(int)
    nb = idx.max() + 1
    order = np.argsort(idx.ravel(), kind="stable")
    bounds = np.searchsorted(idx.ravel()[order], np.arange(nb + 1))
    flat = Ps.ravel()[order]
    med = np.array([np.median(flat[bounds[i]:bounds[i + 1]]) if bounds[i + 1] > bounds[i] else 1.0 for i in range(nb)])
    return maximum_filter(Ps / np.maximum(med[idx], 1e-12), size=3)


def zone_check(P, c, kpp, gs, a_map, max_vec=12, tol_rel=0.02, tol_ang=2.5, c_present=2.5, strong_frac=0.3):
    """Zone-axis (single-crystal) consistency. The two shortest non-collinear Friedel vectors b1, b2 define the observed
    2D lattice; it must explain >= 80 % of the pair vectors (else: not a single zone, return {}). For each material,
    every indexing (hkl1, hkl2) of (b1, b2) with matching lengths (+-tol_rel) and angle (+-tol_ang) gives the zone
    u = hkl1 x hkl2 and a linear map from (h, k, l) to detector position, so ALL the material's reflections in that zone
    can be predicted, including those between the observed lattice points (e.g. SrTiO3 110 in a pattern that only
    shows Si 220-type spots). Returns {material: -(number of predicted strong reflections that are absent)} for the
    best indexing, or -8 when the observed lattice cannot be indexed at all. Absent = contrast < c_present."""
    pairs = gs[gs[:, 2] >= 2]
    if len(pairs) < 3:
        return {}
    V = pairs[np.argsort(pairs[:, 0])][:max_vec, 3:5]
    b1 = V[0]
    cand2 = [v for v in V[1:] if abs(np.cross(b1, v)) / (np.linalg.norm(b1) * np.linalg.norm(v)) > 0.3]
    if not cand2:
        return {}
    b2 = cand2[0]
    B = np.array([b1, b2]).T
    co = np.linalg.solve(B, V.T).T
    if np.mean(np.all(np.abs(co - np.round(co)) < 0.12, axis=1)) < 0.8:
        return {}
    C = contrast_map(P, c)
    H, W = P.shape
    l1, l2 = np.linalg.norm(b1), np.linalg.norm(b2)
    ang12 = np.degrees(np.arccos(np.clip(b1 @ b2 / l1 / l2, -1, 1)))
    gmax = np.hypot(H, W) / 2 * kpp
    out = {}
    for sp in LIT:
        a = a_map[sp]
        hk, hk80 = _HK40[sp], _HK80[sp]
        n = np.linalg.norm(hk, axis=1) / a
        # cubic symmetry: one representative h1 per family (N) is enough; h2 runs over all reflections
        H1, seenN = [], set()
        for h in hk[np.abs(n / l1 - 1) < tol_rel]:
            Nh = int(round(h @ h))
            if Nh not in seenN:
                seenN.add(Nh); H1.append(h)
        H2 = hk[np.abs(n / l2 - 1) < tol_rel]
        tab = ring_table(sp)
        f2max = max(v[0] for v in tab.values())
        best = None
        for h1 in H1:
            for h2 in H2:
                cosang = h1 @ h2 / np.linalg.norm(h1) / np.linalg.norm(h2)
                if abs(np.degrees(np.arccos(np.clip(cosang, -1, 1))) - ang12) > tol_ang:
                    continue
                u = np.cross(h1, h2)
                if not u.any():
                    continue
                M = np.array([h1, h2]).T                                       # 3x2
                allr = hk80[np.abs(hk80 @ u) < 1e-9]
                st, *_ = np.linalg.lstsq(M, allr.T, rcond=None)                  # 2 x K coefficients
                pos = (B @ st).T                                                 # K x 2 (row, col) in 1/Å
                y, x = c[0] + pos[:, 0] / kpp, c[1] + pos[:, 1] / kpp
                rr = np.hypot(*pos.T) / kpp
                on = (y >= 3) & (y < H - 3) & (x >= 3) & (x < W - 3) & (rr > 8)
                N = (allr ** 2).sum(1).astype(int)
                F2 = np.array([tab.get(int(k), (0.0, 0))[0] for k in N])
                strong = on & (F2 >= strong_frac * f2max)
                if not strong.any():
                    continue
                cv = C[np.clip(np.round(y[strong]).astype(int), 0, H - 1), np.clip(np.round(x[strong]).astype(int), 0, W - 1)]
                absent = int((cv < c_present).sum())
                if best is None or absent < best:
                    best = absent
                if best == 0:
                    break
            if best == 0:
                break
        out[sp] = -8.0 if best is None else -float(best)
    return out


def _allowed_ref(sp, hkl):
    h, k, l = (int(round(v)) for v in hkl)
    par = [x % 2 for x in (h, k, l)]
    if sp in ("au", "si"):
        if len(set(par)) != 1:
            return False
        if sp == "si" and all(q == 0 for q in par) and (h + k + l) % 4 == 2:
            return False
    return True


_HK40 = {sp: np.array([h for h in _hkl(40) if _allowed_ref(sp, h)], float) for sp in LIT}
_HK80 = {sp: np.array([h for h in _hkl(80) if _allowed_ref(sp, h)], float) for sp in LIT}
