"""All CTF methods behind one interface: method(name, **opts)(image, row) -> dict.

    ref         TEM-view's reference fitter (emskills ctf-fitter via the kit; Node.js)     [method A]
    v1_blind    Version 1 blind fitter (unchanged code from archive/v1) + its +1.175 nm offset  [B]
    v1_twin     Version 1 twin global search (unchanged code), challenge field only       [C]
    v2_blind    Version 2 blind fitter (calibrated)                                        [D]
    v2_twin     Version 2 twin: global grid + Fisher scoring, no blind input              [E]
    hybrid      blind -> compatibility test -> Fisher-scoring twin refinement -> fallbacks [F]
    ml / ml_phys  machine-learning estimate, alone or refined by physics                   [G]
The validation 'row' gives the specimen field id (the known-specimen scenario for twin/hybrid); for challenge cases
the field is the challenge field 'ch_0_0'.
"""
import json
import sys
import time

import numpy as np

from . import config
from .blind import BlindConfig, BlindCTF
from .physics import polar_to_cart

CAL_FILE = config.RESULTS / "calibration" / "blind_calibration.json"


def load_calibration():
    if CAL_FILE.exists():
        return json.loads(CAL_FILE.read_text())
    return {}


def _v1_path():
    p = str(config.V1 / "solution")
    if p not in sys.path:
        sys.path.insert(0, p)


class Method:
    name = "base"

    def __call__(self, img, row):
        t = time.perf_counter()
        out = self.run(np.asarray(img, float), row)
        out["sec"] = round(time.perf_counter() - t, 3)
        return out


class RefMethod(Method):
    name = "ref"

    def __init__(self):
        sys.path.insert(0, str(config.KIT / "kit"))
        import os
        os.environ.setdefault("TEMVIEW_ROOT", str(config.TEMVIEW))
        os.environ["PATH"] = str(config.NODE.parent) + os.pathsep + os.environ["PATH"]
        os.environ["PYTHONUTF8"] = "1"
        import temview_kit as tk
        self.tem = tk.connect()

    def run(self, img, row):
        r = self.tem.fit_ctf_image(img, config.PIXEL_A, config.KV, config.CS_MM)
        return dict(defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])


class V1Blind(Method):
    name = "v1_blind"

    def __init__(self, bias=-1.1750000000000043):
        _v1_path()
        from blind_ctf import BlindCTF as B1
        self.B, self.bias = B1(), bias

    def run(self, img, row):
        r = self.B.fit(img)
        return dict(defocus_nm=r["defocus_nm"] - self.bias, astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])


class V2Blind(Method):
    name = "v2_blind"

    def __init__(self, calibrated=True, ml_guided=False, **cfg):
        # ml_guided: optional accelerator (needs torch). The CNN (temctf/ml.py, trained on separate simulator fields)
        # proposes a defocus; the physics grid then searches only +- 3 x its test RMSE (results/ml/ml_report.json)
        # instead of -450 ... +200 nm. Same answers on the test split, ~6x fewer grid evaluations. Off by default: the CNN
        # has only seen TEM-view-like spectra.
        self.ml = None
        if ml_guided:
            from . import ml
            self.ml = ml.load_cnn()
            self.ml_half = float(json.load(open(ml.ML / "ml_report.json"))["ml_guided_window_nm"])
        cal = load_calibration() if calibrated else {}
        c = BlindConfig(**cfg)
        if calibrated:
            c.df_bias_nm = cal.get("df_bias_nm", 0.0)
            for k in ("kappa", "sigma0_nm", "kappa_A", "sigma0_A_nm"):
                if k in cal:
                    setattr(c, k, cal[k])
        self.cal_model = cal.get("model") if calibrated else None
        self.B = BlindCTF(c)

    def run(self, img, row):
        dr = None
        if self.ml is not None:
            from . import ml
            p = ml.predict_cnn(self.ml[0], self.ml[1], ml.features(np.asarray(img, float))[None])[0]
            lo, hi = max(self.B.cfg.df_range[0], p[0] - self.ml_half), min(self.B.cfg.df_range[1], p[0] + self.ml_half)
            dr = (lo, hi) if hi - lo > 5 else None
        r = self.B.fit(img, df_range=dr)
        d = r.as_dict()
        if dr is not None:
            d["ml_df_window"] = list(dr)
        if self.cal_model:   # condition-dependent bias model (calibration.py), replaces the constant
            from .calibration import apply_model
            d["defocus_nm"] = d["raw_defocus_nm"] - apply_model(self.cal_model, d)
        return d


class V1Twin(Method):
    name = "v1_twin"

    def __init__(self):
        _v1_path()
        from twin_fit import TwinFitter
        self.F = TwinFitter()

    def run(self, img, row):
        r = self.F.fit(img, poisson=row.get("dose") != "noise-free")
        return dict(defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])


class HybridMethod(Method):
    """Blind estimate -> compatibility -> Fisher-scoring refinement on the twin -> quality checks -> fallbacks."""
    name = "hybrid"

    def __init__(self, n_null=4, use_blind=True, global_fallback=True, wrong_field=False):
        from . import datasets
        self.wrong_field = wrong_field      # robustness test: hand the twin a DIFFERENT field than the one imaged
        self.ds = datasets
        self.blind = V2Blind()
        self.n_null = n_null
        self.use_blind = use_blind
        self.global_fallback = global_fallback
        self.null_ids = datasets.tem_fields("au_cal_")[:n_null]

    def run(self, img, row):
        from .twin import compatibility, fit_hybrid
        from .twin_global import global_search
        poisson = row.get("dose") not in ("noise-free", "nf")
        b = self.blind(img, row)
        fid = row["field"]
        if self.wrong_field:
            pool = sorted(f for f in self.ds.tem_fields(fid.rsplit("_", 1)[0] + "_") if f != fid) or self.null_ids
            fid = pool[sum(map(ord, row["case"])) % len(pool)]
        F = self.ds.field(fid)
        nulls = [self.ds.field(f) for f in self.null_ids if f != fid]
        comp = compatibility(F, img, b, nulls)
        out = dict(blind_defocus_nm=b["defocus_nm"], blind_astigmatism_nm=b["astigmatism_nm"], blind_astigmatism_deg=b["astigmatism_deg"],
                   compat_r=comp["r"], compat_z=comp["z"], shift_row_px=comp["shift_px"][0], shift_col_px=comp["shift_px"][1])
        init = b if self.use_blind else None
        # Blind ring-order margin < 0.02 means the blind solution is ambiguous (no clear Thon rings: noisy graphene has
        # margin <= 0.002, all gold/carbon/ice test images >= 0.15). Then the twin's own global search is run as well
        # and the better-likelihood fit is kept.
        ambiguous = bool(self.global_fallback and float(b.get("margin", np.inf)) < 0.02)
        g, comp2 = None, None
        out.update(blind_margin=float(b.get("margin", np.inf)))
        if (not comp["compatible"] or ambiguous) and self.global_fallback:
            # The blind optics may be wrong (no Thon rings: graphene; defocus outside the blind grid). Ask instead whether
            # ANY optics make this field explain the image: twin global search, then the compatibility test again at
            # those optics. The search maximises r over many settings for the candidate field only, so a stricter
            # threshold (z >= 12) is used; the residual check in fit_hybrid is a second guard (wrong-field test:
            # results/bench/hybrid_wrongfield__test.csv).
            g = global_search(F, img, poisson, df_range=(-450.0, 200.0))
            comp2 = compatibility(F, img, g, nulls, z_min=12.0)
            out.update(compat_retry_z=comp2["z"])
            if comp2["compatible"] and not comp["compatible"]:
                comp, init = comp2, g
        if not comp["compatible"]:
            out.update({k: b[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg", "sigma_df", "sigma_A", "sigma_ang")})
            out.update(selected="blind", reason=f"specimen field incompatible (z={comp['z']:.1f} < 8)")
            return out
        if init is None:
            init = global_search(F, img, poisson)
        gf = (lambda y: global_search(F, y, poisson, df_range=(-450.0, 200.0))) if self.global_fallback else None
        r, info = fit_hybrid(F, img, init, poisson, global_fallback=gf)
        if ambiguous and g is not None and comp2["compatible"] and init is not g:
            r2, info2 = fit_hybrid(F, img, g, poisson, global_fallback=None)
            if r2.nll < r.nll:
                r, info = r2, dict(info2, stage="global (blind ambiguous)")
        sdf, sA, sang = r.sigmas()
        out.update(defocus_nm=r.defocus_nm, astigmatism_nm=r.astigmatism_nm, astigmatism_deg=r.astigmatism_deg,
                   sigma_df=sdf, sigma_A=sA, sigma_ang=sang, chi2_red=r.chi2_red, twin_stage=info["stage"],
                   twin_starts=info["n_starts"], twin_ok=info["quality_ok"])
        if info["quality_ok"]:
            out.update(selected="twin", reason="compatible field; residuals consistent with the noise model")
        else:
            out.update({k: b[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg", "sigma_df", "sigma_A", "sigma_ang")})
            out.update(selected="blind", reason=f"twin residuals inconsistent (chi2/px={r.chi2_red:.3f}); blind kept")
        return out


class V2Twin(Method):
    """Twin without blind input: V1-style global grid (low-passed NCC) + Fisher scoring (V2 optimizer)."""
    name = "v2_twin"

    def __init__(self):
        from . import datasets
        self.ds = datasets

    def run(self, img, row):
        from .twin import fit_local
        from .twin_global import global_search
        poisson = row.get("dose") not in ("noise-free", "nf")
        F = self.ds.field(row["field"])
        g = global_search(F, img, poisson)
        r = fit_local(F, img, (g["defocus_nm"], *polar_to_cart(g["astigmatism_nm"], g["astigmatism_deg"])), poisson)
        sdf, sA, sang = r.sigmas()
        return dict(defocus_nm=r.defocus_nm, astigmatism_nm=r.astigmatism_nm, astigmatism_deg=r.astigmatism_deg,
                    sigma_df=sdf, sigma_A=sA, sigma_ang=sang, chi2_red=r.chi2_red)


def get(name, **opts):
    return {"ref": RefMethod, "v1_blind": V1Blind, "v2_blind": V2Blind, "v1_twin": V1Twin, "v2_twin": V2Twin,
            "hybrid": HybridMethod}[name](**opts)


class HybridV3(HybridMethod):
    """V3 hybrid. Differences from V2 (each switchable for the ablation):
      register   compatibility after translating the twin onto the image (shift-invariant), twin fitted WITH a lateral
                 shift (tx, ty) - a rigid offset of the specimen is not a model failure
      blur       when the twin residuals fail the noise-model check, a detector-blur / linear-drift transfer function is
                 searched (twin.search_blur) and the optics refitted with it; accepted only if the residual check passes
      reliability every result carries `reliable` (False when the route ended in a blind fallback with a small ring-order
                 margin, or when no method passed its quality check)
    """
    name = "hybrid_v3"

    def __init__(self, register=True, blur=True, n_null=4, wrong_field=False):
        super().__init__(n_null=n_null, wrong_field=wrong_field)
        self.register, self.blur = register, blur

    def run(self, img, row):
        from .twin import compatibility, compatibility_registered, fit_hybrid, fit_local, search_blur, expected_chi2_band
        from .twin_global import global_search
        poisson = row.get("dose") not in ("noise-free", "nf")
        b = self.blind(img, row)
        fid = row["field"]
        if self.wrong_field:
            pool = sorted(f for f in self.ds.tem_fields(fid.rsplit("_", 1)[0] + "_") if f != fid) or self.null_ids
            fid = pool[sum(map(ord, row["case"])) % len(pool)]
        F = self.ds.field(fid)
        F.set_mtf(0, 0, 0)
        nulls = [self.ds.field(f) for f in self.null_ids if f != fid]
        for G in nulls:
            G.set_mtf(0, 0, 0)
        comp_fn = compatibility_registered if self.register else compatibility
        comp = comp_fn(F, img, b, nulls)
        margin = float(b.get("margin", np.inf))
        out = dict(blind_defocus_nm=b["defocus_nm"], blind_astigmatism_nm=b["astigmatism_nm"], blind_astigmatism_deg=b["astigmatism_deg"],
                   compat_r=comp["r"], compat_z=comp["z"], shift_row_px=comp["shift_px"][0], shift_col_px=comp["shift_px"][1],
                   blind_margin=margin, blur_sigma_px=0.0, drift_px=0.0, drift_deg=0.0)
        ambiguous = margin < 0.02
        init, g, comp2 = b, None, None
        if not comp["compatible"] or ambiguous:
            g = global_search(F, img, poisson, df_range=(-450.0, 200.0))
            comp2 = comp_fn(F, img, g, nulls, z_min=12.0)
            out.update(compat_retry_z=comp2["z"])
            if comp2["compatible"] and not comp["compatible"]:
                comp, init = comp2, g

        def blind_out(reason):
            out.update({k: b[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg", "sigma_df", "sigma_A", "sigma_ang")})
            out.update(selected="blind", reason=reason, reliable=bool(margin >= 0.02))
            return out
        if not comp["compatible"]:
            return blind_out(f"specimen field incompatible (z={comp['z']:.1f})")
        tx, ty = comp.get("shift_A", (0.0, 0.0)) if self.register else (0.0, 0.0)
        shift = self.register
        lo, hi = expected_chi2_band(img.size)
        okf = (lambda r: lo <= r.chi2_red <= hi) if poisson else (lambda r: r.chi2_red < 1e-3)

        def local(init_d, starts=(0.0, -1.5, 1.5, -3.0, 3.0)):
            Ax0, Ay0 = polar_to_cart(init_d["astigmatism_nm"], init_d["astigmatism_deg"])
            best = None
            for d in starts:
                th0 = (init_d["defocus_nm"] + d, Ax0, Ay0, tx, ty) if shift else (init_d["defocus_nm"] + d, Ax0, Ay0)
                r = fit_local(F, img, th0, poisson, shift=shift)
                if best is None or r.nll < best.nll:
                    best = r
            return best
        if shift:
            r = local(init); stage = "local+shift"
            if not okf(r):
                gf = global_search(F, img, poisson, df_range=(-450.0, 200.0)) if g is None else g
                r2 = local(gf); stage2 = "global+shift"
                if r2.nll < r.nll:
                    r, stage = r2, stage2
        else:
            gf = lambda y: global_search(F, y, poisson, df_range=(-450.0, 200.0))
            r, info = fit_hybrid(F, img, init, poisson, global_fallback=gf)
            stage = info["stage"]
        if ambiguous and g is not None and comp2 is not None and comp2["compatible"]:
            r2 = local(g) if shift else fit_hybrid(F, img, g, poisson, global_fallback=None)[0]
            if r2.nll < r.nll:
                r, stage = r2, "global (blind ambiguous)"
        if not okf(r) and self.blur:
            th = r.theta
            sg, d, ang, _ = search_blur(F, img, th, poisson)
            if sg > 0 or d > 0:
                F.set_mtf(sg, d, ang)
                r2 = fit_local(F, img, th, poisson, shift=shift)
                for _ in range(1):     # one alternation: re-search the blur at the refitted optics
                    sg2, d2, ang2, _ = search_blur(F, img, r2.theta, poisson)
                    F.set_mtf(sg2, d2, ang2)
                    r2 = fit_local(F, img, r2.theta, poisson, shift=shift)
                    sg, d, ang = sg2, d2, ang2
                if r2.nll < r.nll:
                    r, stage = r2, stage + "+blur"
                    out.update(blur_sigma_px=sg, drift_px=d, drift_deg=ang)
                F.set_mtf(0, 0, 0)
        sdf, sA, sang = r.sigmas()
        out.update(defocus_nm=r.defocus_nm, astigmatism_nm=r.astigmatism_nm, astigmatism_deg=r.astigmatism_deg,
                   sigma_df=sdf, sigma_A=sA, sigma_ang=sang, chi2_red=r.chi2_red, twin_stage=stage, twin_ok=bool(okf(r)),
                   fit_shift_x_A=float(r.theta[3]) if shift else 0.0, fit_shift_y_A=float(r.theta[4]) if shift else 0.0)
        if okf(r):
            out.update(selected="twin", reason="compatible field; residuals consistent with the noise model", reliable=True)
            return out
        return blind_out(f"twin residuals inconsistent (chi2/px={r.chi2_red:.3f}); blind kept")


_REGISTRY_V2 = get


def get(name, **opts):
    if name == "hybrid_v3":
        return HybridV3(**opts)
    return _REGISTRY_V2(name, **opts)
