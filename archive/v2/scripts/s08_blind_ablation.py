"""Phase 3c: blind-CTF ablations on the VAL split (model selection only; the test split is not used here).
Each variant changes one setting of the default BlindConfig. Metrics are computed after removing each variant's own
mean defocus offset on val (the offset is calibrated separately in practice), so variants are compared on precision."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import bench, config, scoring

VARIANTS = {
    "default": {},
    "tile128": {"tile": 128}, "tile192": {"tile": 192, "stride": 16}, "tile224_single": {"tile": 224, "stride": 224},
    "stride32": {"stride": 32},
    "tukey": {"window": "tukey"},
    "mask_none": {"mask": "none"}, "mask_robust": {"mask": "robust", "mask_thresh": 5.0},
    "kmax045": {"kmax": 0.45}, "kmax062": {"kmax": 0.62}, "kmin010": {"kmin": 0.10},
    "uniform_weight": {"weight": "uniform"},
    "knots0.03": {"knot_step": 0.03}, "knots0.08": {"knot_step": 0.08},
    "nelder_mead": {"optimizer": "nelder-mead"}, "polar_param": {"param": "polar"},
    "ampphase0.07": {"amp_phase": 0.07}, "ampphase0.15": {"amp_phase": 0.15},
    # second round (after the single-factor results): negative amplitude phase and combinations of the winners
    "ampphase-0.07": {"amp_phase": -0.07}, "ampphase-0.15": {"amp_phase": -0.15},
    "combo1": {"window": "tukey", "kmin": 0.10, "knot_step": 0.08, "stride": 32},
    "combo2": {"window": "tukey", "kmin": 0.10, "knot_step": 0.08, "stride": 32, "kmax": 0.62},
    "combo3": {"window": "tukey", "knot_step": 0.08},
}

if __name__ == "__main__":
    import os
    path = config.RESULTS / "blind_ablation_val.json"
    out = json.load(open(path)) if path.exists() else {}
    names = sys.argv[1:] or list(VARIANTS)
    for name in names:
        opts = VARIANTS[name]
        o = dict(opts); o["calibrated"] = False
        rows = bench.run("v2_blind", "val", workers=14, threads=1, opts=o, tag=f"abl_{name}")
        e_df = np.array([float(r["defocus_nm"]) - float(r["true_df"]) for r in rows])
        off = e_df.mean()
        sc = [scoring.score_ctf(dict(defocus_nm=float(r["defocus_nm"]) - off, astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"]),
                                dict(defocus_nm=r["true_df"], astigmatism_nm=r["true_A"], astigmatism_deg=r["true_ang"])) for r in rows]
        m = scoring.ctf_metrics(rows)
        out[name] = dict(opts=opts, score_offset_removed=round(float(np.mean(sc)), 3), score_ci=scoring.boot_ci(sc), df_offset=round(float(off), 3),
                         df_sd=m["df_sd"], A_rmse=m["A_rmse"], ang_mae_A_ge_3=m["ang_mae_A_ge_3"], fail_rate=m["fail_rate"], sec_mean=m.get("sec_mean"))
        print(name, out[name], flush=True)
        json.dump(out, open(path, "w"), indent=1, default=float)
