"""Official scoring (imported from the kit's score_analysis.py, unmodified) and benchmark metrics."""
import importlib.util
import json
import subprocess
import sys

import numpy as np

from . import config
from .physics import angle_diff_deg

_spec = importlib.util.spec_from_file_location("score_analysis", config.CHALLENGE / "score_analysis.py")
official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official)
case_score = official.case_score


def score_ctf(pred, truth):
    """Official CTF case score; pred/truth dicts with defocus_nm, astigmatism_nm, astigmatism_deg."""
    s = lambda d: {k: str(d[k]) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg") if k in d and d[k] not in (None, "")}
    return official.case_score(s(pred), s(truth))


def score_diff(pred, truth):
    return official.case_score({"specimen": pred["specimen"], "a_A": str(pred["a_A"])},
                               {"specimen": truth["specimen"], "a_A": str(truth["a_A"])})


def run_official(pred_csv, truth_csv):
    o = subprocess.run([sys.executable, str(config.CHALLENGE / "score_analysis.py"), str(pred_csv), str(truth_csv),
                        "--by-dose", str(config.CASES_CSV)], capture_output=True, text=True)
    return json.loads(o.stdout) if o.returncode == 0 else {"error": o.stderr}


def boot_ci(x, n=2000, seed=0, stat=np.mean):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return tuple(np.percentile(b, [2.5, 97.5]).round(3))


def ctf_metrics(rows):
    """rows: dicts with true_df, true_A, true_ang, defocus_nm, astigmatism_nm, astigmatism_deg, score [, sigma_*]."""
    t_df = np.array([float(r["true_df"]) for r in rows]); p_df = np.array([float(r["defocus_nm"]) for r in rows])
    t_A = np.array([float(r["true_A"]) for r in rows]); p_A = np.array([float(r["astigmatism_nm"]) for r in rows])
    t_g = np.array([float(r["true_ang"]) for r in rows]); p_g = np.array([float(r["astigmatism_deg"]) for r in rows])
    s = np.array([float(r["score"]) for r in rows])
    e_df, e_A = p_df - t_df, p_A - t_A
    e_g = np.abs(angle_diff_deg(p_g, t_g))
    big = t_A >= 3
    fail = (np.abs(e_df) > 5) | (np.abs(e_A) > 3)
    m = dict(n=len(rows), score=round(float(s.mean()), 2), score_ci95=boot_ci(s),
             df_bias=round(float(e_df.mean()), 3), df_sd=round(float(e_df.std()), 3), df_mae=round(float(np.abs(e_df).mean()), 3),
             df_medae=round(float(np.median(np.abs(e_df))), 3), df_rmse=round(float(np.sqrt((e_df**2).mean())), 3),
             df_p95=round(float(np.percentile(np.abs(e_df), 95)), 3), df_max=round(float(np.abs(e_df).max()), 3),
             A_bias=round(float(e_A.mean()), 3), A_mae=round(float(np.abs(e_A).mean()), 3), A_rmse=round(float(np.sqrt((e_A**2).mean())), 3),
             A_p95=round(float(np.percentile(np.abs(e_A), 95)), 3),
             ang_mae_A_ge_3=round(float(e_g[big].mean()), 3) if big.any() else None,
             ang_p95_A_ge_3=round(float(np.percentile(e_g[big], 95)), 3) if big.any() else None,
             fail_rate=round(float(fail.mean()), 4), fail_ci95=boot_ci(fail.astype(float)))
    if all(r.get("sigma_df") not in (None, "", "nan") for r in rows):
        sd = np.array([float(r["sigma_df"]) for r in rows]); sA = np.array([float(r["sigma_A"]) for r in rows])
        ok = np.isfinite(sd) & (sd > 0)
        if ok.any():
            z = np.abs(e_df[ok] / sd[ok]); zA = np.abs(e_A[ok] / np.maximum(sA[ok], 1e-9))
            m.update(cov68_df=round(float((z < 1).mean()), 3), cov95_df=round(float((z < 1.96).mean()), 3),
                     cov68_A=round(float((zA < 1).mean()), 3), cov95_A=round(float((zA < 1.96).mean()), 3))
    if all("sec" in r for r in rows):
        t = np.array([float(r["sec"]) for r in rows])
        m.update(sec_mean=round(float(t.mean()), 3), sec_median=round(float(np.median(t)), 3))
    return m
