"""Physics prior and empirical-Bayes pooling for the lattice parameter (Part B).

In TEM-view (and in a real column) a specimen's lattice parameter is not free: a = a0 * (1 + alpha * (T - 293 K)), with
the holder temperature T inside the holder's range (TEM-view js/holder.js: 4.2 K ... 1473 K) and alpha the specimen's
linear expansion coefficient (js/physics.js). Two levels of prior information follow:

1. **Physical range (NOT applied; corrected in V3):** TEM-view's thermal curve gives a in [a0 (1 + alpha (4.2 - 293)),
   a0 (1 + alpha (1473 - 293))]. V2's documentation said estimates outside it are clipped "always"; the code never called
   clip_physical, and clipping would be wrong for real or XYZ crystals off the thermal curve (strained, doped, other
   compositions). clip_physical() is kept only as a diagnostic helper; no prediction path calls it.
2. **Empirical-Bayes prior (batch mode):** the cases of one batch usually share an acquisition protocol. Each lattice is
   drawn from a mixture: room temperature (a = a0), thermal (T ~ U(4.2, 1473 K)), or free (a within a0 +- 3 %, for crystals
   off TEM-view's thermal curve). The weights are estimated by EM from the batch itself, using each case's own likelihood. Silicon (tiny alpha) carries almost no information, while
   SrTiO3 and Au carry a lot. Each case then gets the posterior over T, mapped to a. Its reported a maximises the expected
   challenge score E[exp(-(a - a_true)^2 / 0.02^2)], the Bayes decision for this metric.

   No truth is used. The prior is fitted to the batch's own measurements, and the estimator is validated on independent
   simulated batches with known lattices (V2: scripts/s15_diff_prior_validate.py; V3: scripts/v3_14_pool_validate.py,
   nominal / heated / strained / mixed / small / outlier-heavy / wrong-material / composition sweeps). Pooling changes
   only the lattice value, never the material. When the batch shows heating (pi -> 1), the posterior reduces to the measurement inside the
   physical range.
   **Assumption:** cases in a batch are exchangeable draws from one protocol. If that is false (e.g. one heated case
   among many room-temperature cases), a weak single measurement is pulled toward room temperature. Its posterior
   standard deviation and the 'eb_shrunk' flag say so.
"""
import numpy as np

A0 = {"au": 4.078, "si": 5.431, "sto": 3.905}
ALPHA = {"au": 1.42e-5, "si": 2.6e-6, "sto": 1.1e-5}         # TEM-view js/physics.js
T_MIN, T_MAX, T_ROOM = 4.2, 1473.0, 293.0                     # TEM-view js/holder.js (lhe min, heat max, room)
ROOM_SD = 1.0                                                 # K: room holder jitter 0.2 K plus margin
EPS_ROUND = 1e-4                                              # TEM-view rounds eps to 1e-4 (half-width 5e-5)


def a_range(sp):
    return A0[sp] * (1 + ALPHA[sp] * (T_MIN - T_ROOM)), A0[sp] * (1 + ALPHA[sp] * (T_MAX - T_ROOM))


def clip_physical(sp, a):
    lo, hi = a_range(sp)
    if not np.isfinite(a):
        return a, False
    return float(np.clip(a, lo, hi)), bool(a < lo or a > hi)


def _lik(a_obs, sig, a_grid, nu=3.0):
    """Student-t likelihood (heavy tails: the blind sigma under-covers at 95 %)."""
    z = (a_obs - a_grid) / sig
    return (1 + z * z / nu) ** (-(nu + 1) / 2) / sig


FREE_FRAC = 0.03      # 'free lattice' component: a uniform within a0 (1 +- 3 %) (custom / strained / doped crystals)


def pool(cases, sigma_floor=0.0015, nu=3.0, weights=None, iters=300):
    """Three-component empirical-Bayes prior, weights estimated by EM from the batch itself:
       room  - T = 293 K (point mass)          a = a0
       therm - T ~ U(4.2, 1473 K)              a = a0 (1 + alpha (T - 293))
       free  - a ~ U(a0 (1 - 3 %), a0 (1 + 3 %)): lattices off TEM-view's thermal curve
    If the batch contains off-curve lattices, 'free' takes weight and the prior stops pulling toward the curve.
    cases: list of dicts with specimen, a_A, sigma_a.  Returns (per-case dicts, weights dict).
    Per case: a_eb (Bayes decision for the challenge metric), a_post_mean, a_post_sd, p_room, p_free, eb_shrunk.
    """
    Tg = np.linspace(T_MIN, T_MAX, 295)
    comps = []
    for c in cases:
        sp = c["specimen"]
        if sp not in A0 or not np.isfinite(c.get("a_A", np.nan)):
            comps.append(None); continue
        s = max(float(c.get("sigma_a") or sigma_floor), sigma_floor)
        a_t = A0[sp] * (1 + ALPHA[sp] * (Tg - T_ROOM))
        a_f = A0[sp] * np.linspace(1 - FREE_FRAC, 1 + FREE_FRAC, 241)
        comps.append(dict(sp=sp, a_t=a_t, a_f=a_f, Lr=float(_lik(c["a_A"], s, np.array([A0[sp]]), nu)[0]),
                          Lt=_lik(c["a_A"], s, a_t, nu), Lf=_lik(c["a_A"], s, a_f, nu)))
    w = np.array([1 / 3, 1 / 3, 1 / 3]) if weights is None else np.asarray(weights, float)
    used = [c for c in comps if c is not None]
    if weights is None and used:
        M = np.array([[c["Lr"], c["Lt"].mean(), c["Lf"].mean()] for c in used])
        for _ in range(iters):                                   # EM on the mixture weights
            R = M * w[None, :]
            R /= R.sum(1, keepdims=True) + 1e-300
            new = (R.sum(0) + 0.5) / (len(used) + 1.5)          # Jeffreys-like smoothing
            if np.abs(new - w).max() < 1e-8:
                w = new; break
            w = new
    out = []
    for c, case in zip(comps, cases):
        if c is None:
            out.append(dict(a_eb=case.get("a_A", np.nan), a_post_mean=np.nan, a_post_sd=np.nan, p_room=np.nan, p_free=np.nan,
                            eb_shrunk=False))
            continue
        a_pts = np.concatenate([[A0[c["sp"]]], c["a_t"], c["a_f"]])
        wt = np.concatenate([[w[0] * c["Lr"]], w[1] * c["Lt"] / len(c["a_t"]), w[2] * c["Lf"] / len(c["a_f"])])
        Z = wt.sum(); wt = wt / Z
        mean = float((wt * a_pts).sum()); sd = float(np.sqrt((wt * (a_pts - mean) ** 2).sum()))
        keep = wt > 1e-6 * wt.max()
        ap, wp = a_pts[keep], wt[keep]
        lo, hi = A0[c["sp"]] * (1 - FREE_FRAC), A0[c["sp"]] * (1 + FREE_FRAC)
        cand = np.linspace(lo, hi, 300)
        es = (wp[None, :] * np.exp(-((cand[:, None] - ap[None, :]) / 0.02) ** 2)).sum(1)
        j = int(np.argmax(es))
        fine = np.linspace(cand[max(j - 1, 0)], cand[min(j + 1, len(cand) - 1)], 41)
        es2 = (wp[None, :] * np.exp(-((fine[:, None] - ap[None, :]) / 0.02) ** 2)).sum(1)
        a_eb = float(fine[int(np.argmax(es2))])
        s = max(float(case.get("sigma_a") or sigma_floor), sigma_floor)
        out.append(dict(a_eb=a_eb, a_post_mean=mean, a_post_sd=sd, p_room=float(wt[0]),
                        p_free=float(wt[-len(c["a_f"]):].sum()), eb_shrunk=bool(abs(a_eb - case["a_A"]) > s)))
    return out, dict(room=float(w[0]), thermal=float(w[1]), free=float(w[2]))
