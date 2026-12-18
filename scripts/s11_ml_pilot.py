"""Phase 6: ML pilot. Run with the venv python (torch):  python scripts/s11_ml_pilot.py [N_TRAIN]

1. generate N_TRAIN training samples (train fields) and 2000 test samples (held-out fields)       -> data/ml/
2. ridge regression baseline; small CNN with learning curve over training-set size                 -> results/ml/
3. 'ML alone' vs 'physics alone' vs 'ML -> physics' on the CTF TEST split (the physics benchmark images):
   ML -> physics = the blind fitter's local least-squares refinement started from the CNN estimate (no grid search).
Keep-or-drop rule: ML is adopted in the pipeline only if ML -> physics beats physics alone on accuracy, or matches it
at clearly lower runtime, on the held-out test split.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, ml

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    ml.ML.mkdir(parents=True, exist_ok=True)
    tr = np.load(ml.generate(N, "train", seed=1)); te = np.load(ml.generate(2000, "test", seed=2))
    Xtr, Ytr, Xte, Yte = tr["X"], tr["Y"], te["X"], te["Y"]
    report = {"n_train": int(N), "n_test": int(len(Xte)), "train_fields": sorted(set(tr["field"].tolist())),
              "test_fields": sorted(set(te["field"].tolist()))}
    assert not set(report["train_fields"]) & set(report["test_fields"]), "field leakage"
    # ridge baseline
    from sklearn.linear_model import Ridge
    t0 = time.time()
    rg = Ridge(alpha=10.0).fit(Xtr.reshape(len(Xtr), -1), Ytr)
    pr = rg.predict(Xte.reshape(len(Xte), -1))
    report["ridge"] = dict(rmse=np.sqrt(((pr - Yte) ** 2).mean(0)).round(3).tolist(), sec=round(time.time() - t0, 1))
    print("ridge", report["ridge"], flush=True)
    # CNN learning curve
    curves = {}
    for n in sorted({min(N, k) for k in (2500, 5000, 10000, N)}):
        t0 = time.time()
        net, norm, curve = ml.train_cnn(Xtr[:n], Ytr[:n], Xte, Yte, epochs=25 if n < N else 30, log=(n == N))
        p = ml.predict_cnn(net, norm, Xte)
        e = p - Yte
        curves[n] = dict(rmse=np.sqrt((e**2).mean(0)).round(3).tolist(), mae=np.abs(e).mean(0).round(3).tolist(),
                         p95_df=float(np.percentile(np.abs(e[:, 0]), 95)), sec=round(time.time() - t0, 1), curve=curve)
        print("cnn n=%d" % n, {k: v for k, v in curves[n].items() if k != "curve"}, flush=True)
    report["cnn_learning_curve"] = curves
    import torch
    torch.save({"state_dict": net.state_dict(), "norm": [norm[0].tolist(), norm[1].tolist()], "width": 32,
                "features": "temctf.ml.features(tile=128, stride=32, out=64)"}, ml.ML / "cnn_ctf.pt")
    # ML vs physics vs ML->physics on the physics TEST images
    from temctf import datasets, scoring
    from temctf.blind import BlindCTF
    from temctf.methods import load_calibration
    from temctf.calibration import apply_model
    from temctf.physics import cart_to_polar
    cal = load_calibration()
    B = BlindCTF(kappa=cal.get("kappa", 1), sigma0_nm=cal.get("sigma0_nm", 0))
    rows = datasets.read("test")[::2]
    res = {"ml": [], "ml_phys": [], "sec_ml_phys": [], "ml_grid": [], "sec_ml_grid": []}
    half = float(max(20.0, 3 * curves[max(curves)]["rmse"][0]))     # ML-guided defocus window: +-3 test RMSE, >= 20 nm
    report["ml_guided_window_nm"] = half
    for r in rows:
        y = datasets.render(r)
        t = dict(defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])
        p = ml.predict_cnn(net, norm, ml.features(y)[None])[0]
        A, ang = cart_to_polar(p[1], p[2])
        res["ml"].append(scoring.score_ctf(dict(defocus_nm=p[0], astigmatism_nm=A, astigmatism_deg=ang), t))
        t0 = time.perf_counter()
        P_, b_, w_, _ = B.prepare(y)
        rss, x, _ = B._refine(P_, w_, np.array([p[0], p[1] if abs(p[1]) > 0.3 else 0.3, p[2]]))
        A2, ang2 = cart_to_polar(x[1], x[2])
        d = dict(raw_defocus_nm=x[0], astigmatism_nm=A2)
        dfc = x[0] - (apply_model(cal["model"], d) if "model" in cal else cal.get("df_bias_nm", 0))
        res["sec_ml_phys"].append(time.perf_counter() - t0)
        res["ml_phys"].append(scoring.score_ctf(dict(defocus_nm=dfc, astigmatism_nm=A2, astigmatism_deg=ang2), t))
        t0 = time.perf_counter(); B.fit(y); res.setdefault("sec_phys_same", []).append(time.perf_counter() - t0)  # fair runtime
        # ML-guided grid: the full blind fit, but its defocus grid restricted to the CNN estimate +- half
        t0 = time.perf_counter()
        lo, hi = max(B.cfg.df_range[0], p[0] - half), min(B.cfg.df_range[1], p[0] + half)
        g = B.fit(y, df_range=(lo, hi) if hi - lo > 5 else None)
        d = dict(raw_defocus_nm=g.raw_defocus_nm, astigmatism_nm=g.astigmatism_nm)
        dfc = g.raw_defocus_nm - (apply_model(cal["model"], d) if "model" in cal else cal.get("df_bias_nm", 0))
        res["sec_ml_grid"].append(time.perf_counter() - t0)
        res["ml_grid"].append(scoring.score_ctf(dict(defocus_nm=dfc, astigmatism_nm=g.astigmatism_nm, astigmatism_deg=g.astigmatism_deg), t))
    from temctf import bench
    phys = {x["case"]: float(x["score"]) for x in bench.load("v2_blind", "test")}
    psec = {x["case"]: float(x["sec"]) for x in bench.load("v2_blind", "test")}
    ps = [phys[r["case"]] for r in rows]
    report["comparison_on_ctf_test"] = {
        "n": len(rows),
        "ml_alone": dict(score=round(float(np.mean(res["ml"])), 2), ci=scoring.boot_ci(res["ml"])),
        "physics_alone (v2_blind)": dict(score=round(float(np.mean(ps)), 2), ci=scoring.boot_ci(ps),
                                         sec_bench=round(float(np.mean([psec[r["case"]] for r in rows])), 2),
                                         sec_same_process=round(float(np.mean(res["sec_phys_same"])), 2)),
        "ml_then_physics": dict(score=round(float(np.mean(res["ml_phys"])), 2), ci=scoring.boot_ci(res["ml_phys"]),
                                sec=round(float(np.mean(res["sec_ml_phys"])), 2), n_worse_than_physics_by_5=int(sum(
                                    a < b - 5 for a, b in zip(res["ml_phys"], ps)))),
        "ml_guided_grid_then_physics": dict(score=round(float(np.mean(res["ml_grid"])), 2), ci=scoring.boot_ci(res["ml_grid"]),
                                            sec=round(float(np.mean(res["sec_ml_grid"])), 2), n_worse_than_physics_by_5=int(sum(
                                                a < b - 5 for a, b in zip(res["ml_grid"], ps))))}
    print(json.dumps(report["comparison_on_ctf_test"], indent=1, default=float))
    json.dump(report, open(ml.ML / "ml_report.json", "w"), indent=1, default=float)
