"""Blind-fitter calibration from labelled CALIBRATION-split results only (never val/test, never challenge cases).

Models of the raw defocus error e = raw_df - true_df, fitted by least squares and compared with leave-one-FIELD-out CV:
    none       e = 0
    constant   e = c
    linear     e = c0 + c1 * raw_df
    physical   e = c0 + c1 * raw_df + c2 * A1        (defocus- and astigmatism-dependent shift of zero positions)
    nonlinear  e = gradient-boosted trees on (raw_df, A1, corr, spot_frac)  (sklearn)
Uncertainty calibration: kappa = inflation of the least-squares sigma so that the |z| < 1 fraction is 68% on cal,
plus a floor sigma_0 (model error that does not shrink with dose), sigma^2 = (kappa*s)^2 + sigma_0^2.
"""
import json

import numpy as np

FEATS = {"constant": [], "linear": ["raw_defocus_nm"], "physical": ["raw_defocus_nm", "astigmatism_nm"]}


def _X(rows, feats):
    return np.column_stack([np.ones(len(rows))] + [[float(r[f]) for r in rows] for f in feats])


def fit_model(rows, kind):
    e = np.array([float(r["raw_defocus_nm"]) - float(r["true_df"]) for r in rows])
    if kind == "none":
        return {"kind": "none"}
    if kind in FEATS:
        beta, *_ = np.linalg.lstsq(_X(rows, FEATS[kind]), e, rcond=None)
        return {"kind": kind, "feats": FEATS[kind], "beta": beta.tolist()}
    if kind == "nonlinear":
        from sklearn.ensemble import GradientBoostingRegressor
        F = ["raw_defocus_nm", "astigmatism_nm", "corr", "spot_frac"]
        X = np.array([[float(r[f]) for f in F] for r in rows])
        m = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(X, e)
        return {"kind": kind, "feats": F, "obj": m}
    raise ValueError(kind)


def apply_model(model, r):
    k = model["kind"]
    if k == "none":
        return 0.0
    if k == "nonlinear":
        return float(model["obj"].predict(np.array([[float(r[f]) for f in model["feats"]]]))[0])
    x = np.r_[1.0, [float(r[f]) for f in model["feats"]]]
    return float(x @ np.array(model["beta"]))


def lofo_cv(rows, kind):
    """Leave-one-field-out: predict each field's errors from a model fitted on the other fields."""
    fields = sorted({r["field"] for r in rows})
    out = []
    for f in fields:
        tr = [r for r in rows if r["field"] != f]
        te = [r for r in rows if r["field"] == f]
        m = fit_model(tr, kind)
        for r in te:
            out.append(float(r["raw_defocus_nm"]) - apply_model(m, r) - float(r["true_df"]))
    out = np.array(out)
    return dict(kind=kind, bias=round(float(out.mean()), 4), sd=round(float(out.std()), 4),
                rmse=round(float(np.sqrt((out**2).mean())), 4), p95=round(float(np.percentile(np.abs(out), 95)), 4))


def calibrate_sigma(rows, model):
    """kappa and floor sigma_0 such that z = e / sqrt((kappa s)^2 + s0^2) has unit variance with 68% inside 1."""
    e = np.array([float(r["raw_defocus_nm"]) - apply_model(model, r) - float(r["true_df"]) for r in rows])
    s = np.array([float(r["sigma_df"]) for r in rows])
    best = None
    for s0 in np.linspace(0, 0.5, 51):
        for kappa in np.linspace(0.5, 20, 196):
            z = np.abs(e) / np.sqrt((kappa * s) ** 2 + s0**2)
            c68, c95 = (z < 1).mean(), (z < 1.96).mean()
            loss = (c68 - 0.6827) ** 2 + (c95 - 0.9545) ** 2
            if best is None or loss < best[0]:
                best = (loss, kappa, s0, c68, c95)
    return dict(kappa=round(float(best[1]), 3), sigma0=round(float(best[2]), 3), cal_cov68=round(float(best[3]), 3),
                cal_cov95=round(float(best[4]), 3))


def save(path, d):
    d = {k: v for k, v in d.items() if k != "model" or v.get("kind") != "nonlinear"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1))
