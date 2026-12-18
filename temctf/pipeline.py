"""One-command analysis.

    python -m temctf.pipeline ctf  IMAGE  [--pixel-A 0.892857 --kV 200 --Cs-mm 1.2] [--calibration sim|none]
                                          [--field DUMP_ID] [--json out.json]
    python -m temctf.pipeline diff PATTERN --k-per-px K  [--method v3|v2] [--json out.json]
    python -m temctf.pipeline challenge            (all 92 challenge cases -> local_predictions/, scripts/s10)

ctf: V2 blind fit with uncertainties and flags. With --field (a dumped specimen field id, i.e. the specimen is
known to the digital twin), the hybrid workflow runs: compatibility test -> Poisson twin refinement -> fallback.
Outputs estimates +- 1 sigma, fit quality, a confidence class and the selected method with its reason.
"""
import argparse
import json
import sys

import numpy as np


def confidence(d):
    """Confidence class from calibrated sigmas and fit diagnostics (thresholds documented in REPORT.md)."""
    s = d.get("sigma_df", np.nan)
    flags = []
    if not np.isfinite(s):
        flags.append("no uncertainty")
    from .post.reliability import MARGIN_MIN, SIGMA_DF_MAX_NM
    if d.get("margin", np.inf) < MARGIN_MIN:           # V3: 0.05 (was 0.02), chosen on development data
        flags.append(f"ring-order ambiguity: alternative solution within {MARGIN_MIN:.0%} RSS")
    if np.isfinite(s) and s > SIGMA_DF_MAX_NM and d.get("selected", "blind") != "twin":
        flags.append(f"broad defocus uncertainty (> {SIGMA_DF_MAX_NM} nm): smeared Thon rings (drift / blur?)")
    if d.get("astigmatism_nm", 99) < 3 and d.get("sigma_ang", 0) > 10:
        flags.append("astigmatism axis poorly determined (small A1)")
    if d.get("defocus_nm", -100) > -15:
        flags.append("near focus: few Thon rings")
    cls = "high" if (np.isfinite(s) and s < 0.5 and not flags) else ("medium" if np.isfinite(s) and s < 2 else "low")
    if any(("ambiguity" in f) or ("smeared" in f) for f in flags):
        cls = "low"
    return cls, flags


def run_ctf(path, pixel_A=None, kV=None, Cs_mm=None, calibration="sim", field=None):
    from . import config, io
    from .blind import BlindConfig, BlindCTF
    from .methods import load_calibration
    from .calibration import apply_model
    y, meta = io.load(path)
    px = pixel_A or meta["pixel_A"] or config.PIXEL_A
    cfg = BlindConfig(pixel_A=px, kV=kV or meta["kV"] or config.KV, Cs_mm=Cs_mm or meta["Cs_mm"] or config.CS_MM)
    cal = load_calibration() if calibration == "sim" else {}
    for k in ("kappa", "sigma0_nm", "kappa_A", "sigma0_A_nm"):
        if k in cal:
            setattr(cfg, k, cal[k])
    r = BlindCTF(cfg).fit(y).as_dict()
    if "model" in cal:
        r["defocus_nm"] = r["raw_defocus_nm"] - apply_model(cal["model"], r)
    r["calibration"] = "simulated gold-on-carbon (V2 CAL split)" if cal else "none (raw fit)"
    r["method"] = "v2_blind"
    if field:
        from .methods import HybridMethod
        h = HybridMethod()(y, {"field": field, "dose": "counts" if io.counts_like(y) else "noise-free"})
        r.update({k: v for k, v in h.items() if not isinstance(v, (list, dict))})
        r["method"] = "hybrid:" + h.get("selected", "?")
    r["confidence"], r["flags"] = confidence(r)
    from .post import reliability
    reliability.apply(r)
    r["metadata"] = {k: v for k, v in meta.items() if k != "source"}
    r["pixel_A_used"] = px
    return r


def run_diff(path, k_per_px=None, method="v3"):
    """V3 (default): frozen options + calibration from results/v3/diff if present; v2: the previous classifier."""
    from . import config, diff3, diffraction, io
    y, meta = io.load(path)
    kpp = k_per_px or meta["k_per_px_invA"]
    if not kpp:
        raise SystemExit("diffraction needs --k-per-px (1/Å per pixel); the file does not record it")
    if method == "v2":
        r = diffraction.analyze(y, kpp)
    else:
        fz, cf = config.RESULTS / "v3/diff/frozen_choice.json", config.RESULTS / "v3/diff/calibration.json"
        opts = json.loads(fz.read_text())["opts"] if fz.exists() else None
        cal = json.loads(cf.read_text()) if cf.exists() else {}
        r = diff3.analyze(y, kpp, opts, cal)
        r["calibrated"] = bool(cal)
    r["k_per_px_used"] = kpp
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="temctf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ctf"); a.add_argument("path"); a.add_argument("--pixel-A", type=float); a.add_argument("--kV", type=float)
    a.add_argument("--Cs-mm", type=float); a.add_argument("--calibration", default="sim", choices=["sim", "none"])
    a.add_argument("--field"); a.add_argument("--json")
    d = sub.add_parser("diff"); d.add_argument("path"); d.add_argument("--k-per-px", type=float); d.add_argument("--json")
    d.add_argument("--method", default="v3", choices=["v3", "v2"])
    sub.add_parser("challenge")
    args = ap.parse_args(argv)
    if args.cmd == "challenge":
        import runpy
        from . import config
        sys.argv = ["s10"]
        runpy.run_path(str(config.V3 / "scripts" / "s10_challenge_predict.py"), run_name="__main__")
        return
    r = run_ctf(args.path, args.pixel_A, args.kV, args.Cs_mm, args.calibration, args.field) if args.cmd == "ctf" else run_diff(args.path, args.k_per_px, args.method)
    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items() if k != "candidates"}
    txt = json.dumps(clean, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if getattr(args, "json", None):
        open(args.json, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
