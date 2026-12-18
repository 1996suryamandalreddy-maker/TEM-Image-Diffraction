"""Collect every benchmark into results/summary.json and draw the report figures (figures/*.png).

Kinds of evidence are kept apart:
  independent  - truth = simulation parameters on held-out fields (results/bench/*__test.csv and stress sets)
  agreement    - challenge cases: methods compared with each other (no truth exists here); never called accuracy
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from temctf import bench, config, scoring

FIG = config.FIG
FIG.mkdir(parents=True, exist_ok=True)
S = {"independent_ctf": {}, "stress": {}, "independent_diffraction": {}, "agreement_challenge": {}, "notes": []}
KEYS = ("n", "score", "score_ci95", "df_bias", "df_sd", "df_mae", "df_p95", "A_bias", "A_rmse", "A_p95", "ang_mae_A_ge_3",
        "fail_rate", "cov68_df", "cov95_df", "cov68_A", "cov95_A", "sec_mean", "sec_median")


def short(m):
    return {k: m.get(k) for k in KEYS if k in m}


# ---------------------------------------------------------------- CTF test split
methods = ["ref", "v1_blind", "v2_blind_narrow", "v2_blind", "v1_twin", "v2_twin", "hybrid", "hybrid_wrongfield"]
for m in methods:
    rows = bench.load(m, "test")
    if rows:
        s = bench.summary(rows)
        S["independent_ctf"][m] = {g: short(v) for g, v in s.items() if isinstance(v, dict)}
        if any(r.get("selected") for r in rows):
            S["independent_ctf"][m]["selected_counts"] = {k: sum(r.get("selected") == k for r in rows) for k in ("twin", "blind")}

# ---------------------------------------------------------------- stress sets
for ds in ("dose", "defocus", "astig", "specimen", "imperf"):
    for m in ("v1_blind", "v2_blind_narrow", "v2_blind", "hybrid"):
        rows = bench.load(m, ds)
        if rows:
            s = bench.summary(rows)
            S["stress"].setdefault(ds, {})[m] = {g: short(v) for g, v in s.items() if isinstance(v, dict)}

# ---------------------------------------------------------------- diffraction
sig = json.load(open(config.RESULTS / "diff_field_signal.json")) if (config.RESULTS / "diff_field_signal.json").exists() else {}
for m in ("v1_blind", "v2_blind"):
    p = config.RESULTS / "bench" / f"{m}__diff_test.csv"
    if not p.exists():
        continue
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        v = sig.get(r["field"], {"C": 1e9, "C_over_ref": 9})
        r["signal"] = "strong" if (v["C"] > 1000 or v["C_over_ref"] >= 2.5) else "weak"
    out = {}
    for name, sub in [("all", rows), ("strong signal", [r for r in rows if r["signal"] == "strong"]),
                      ("weak signal (no clear Bragg peaks)", [r for r in rows if r["signal"] == "weak"])]:
        for key in (None, "specimen", "L_mm", "dose"):
            groups = {None: sub} if key is None else {f"{key}={g}": [r for r in sub if r[key] == g] for g in sorted({r[key] for r in sub})}
            for g, gg in groups.items():
                if not gg:
                    continue
                ok = np.array([r["pred_specimen"] == r["specimen"] for r in gg])
                e = np.array([float(r["pred_a_A"]) - float(r["a_A"]) for r in gg if r["pred_specimen"] == r["specimen"] and r["pred_a_A"] not in ("", "nan")])
                sc = [float(r["score"]) for r in gg]
                out[f"{name}" + (f" | {g}" if g else "")] = dict(n=len(gg), id_acc=round(float(ok.mean()), 4), score=round(float(np.mean(sc)), 2),
                                                                 score_ci95=scoring.boot_ci(sc), a_mae=round(float(np.abs(e).mean()), 4) if len(e) else None,
                                                                 a_bias=round(float(e.mean()), 4) if len(e) else None,
                                                                 a_p95=round(float(np.percentile(np.abs(e), 95)), 4) if len(e) else None)
        if m == "v2_blind":
            weak = [r for r in sub if r["signal"] == "weak"]
            if weak and name.startswith("weak"):
                flagged = np.array([bool(r.get("pred_flag")) for r in weak]); wrong = np.array([r["pred_specimen"] != r["specimen"] for r in weak])
                out[name + " | failure detection"] = dict(flagged_rate=round(float(flagged.mean()), 3),
                                                          wrong_and_flagged=round(float((flagged & wrong).sum() / max(wrong.sum(), 1)), 3))
    S["independent_diffraction"][m] = out

# ---------------------------------------------------------------- challenge: agreement only
P = {}
for p in sorted((config.V2 / "submissions").glob("predictions_*.csv")):
    P[p.stem.replace("predictions_", "")] = {r["case"]: r for r in csv.DictReader(open(p))}
if "hybrid" in P:
    for m, pr in P.items():
        if m == "hybrid":
            continue
        sc_c, sc_d = [], []
        for c, ref in P["hybrid"].items():
            o = pr.get(c)
            if not o:
                continue
            if ref["defocus_nm"] and o.get("defocus_nm"):
                sc_c.append(scoring.score_ctf(o, ref))
            if ref.get("specimen") and o.get("specimen"):
                sc_d.append(scoring.score_diff(o, ref))
        S["agreement_challenge"][f"{m} vs hybrid"] = dict(ctf_agreement_score=round(float(np.mean(sc_c)), 2) if sc_c else None,
                                                          diff_agreement_score=round(float(np.mean(sc_d)), 2) if sc_d else None,
                                                          n_ctf=len(sc_c), n_diff=len(sc_d))
S["notes"].append("independent_ctf.v1_twin: V1's twin always uses the challenge field ch_0_0; on held-out fields its scores "
                  "reflect the wrong field, not the method. Not an accuracy estimate.")
S["notes"].append("agreement_challenge scores use another method's estimates in place of truth: they measure consistency, not accuracy.")
for f in ("calibration/blind_calibration.json", "calibration/diff_calibration.json", "blind_ablation_val.json", "ml/ml_report.json",
          "diff_twin_validation.json", "diff_prior_validation.json", "bias_physics/bias_physics.json", "timing.json"):
    p = config.RESULTS / f
    if p.exists():
        d = json.loads(p.read_text())
        if f.startswith("bias"):
            d = d.get("summary", d)
        if f.startswith("blind_ablation"):
            d = {k: {kk: v[kk] for kk in ("score_offset_removed", "score_ci", "df_sd", "A_rmse", "sec_mean") if kk in v} for k, v in d.items()}
        if f.startswith("ml"):
            d = {k: v for k, v in d.items() if k in ("n_train", "n_test", "ridge", "comparison_on_ctf_test")}
        S[f.split("/")[-1].replace(".json", "")] = d
json.dump(S, open(config.RESULTS / "summary.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- figures
def bars(ax, groups, data, title, ylabel="mean case score"):
    ms = list(data)
    w = 0.8 / max(len(ms), 1)
    for i, m in enumerate(ms):
        v = [data[m].get(g, {}).get("score", np.nan) for g in groups]
        lo = [data[m].get(g, {}).get("score_ci95", (np.nan, np.nan))[0] for g in groups]
        hi = [data[m].get(g, {}).get("score_ci95", (np.nan, np.nan))[1] for g in groups]
        x = np.arange(len(groups)) + i * w
        v, lo, hi = (np.array(q, float) for q in (v, lo, hi))
        err = np.nan_to_num(np.clip(np.vstack([v - lo, hi - v]), 0, None))
        ax.bar(x, v, w, label=m, yerr=err, capsize=2)
    ax.set_xticks(np.arange(len(groups)) + w * (len(ms) - 1) / 2); ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10); ax.set_ylabel(ylabel); ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))


if S["independent_ctf"]:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    # v1_twin is hard-wired to the challenge field (V1 twin_fit.py); on other fields it measures field mismatch, not the
    # method, so it is left out of the accuracy figure (its numbers stay in summary.json with this note).
    d = {m: v for m, v in S["independent_ctf"].items() if m != "v1_twin"}
    bars(ax, ["all", "50", "200", "1000", "noise-free"], d, "Part A on held-out gold fields (independent truth), 95 % bootstrap CI")
    ax.set_ylim(70, 101)
    plt.tight_layout(); plt.savefig(FIG / "ctf_test_by_dose.png", dpi=120); plt.close()
for ds, title in (("dose", "dose sweep"), ("defocus", "defocus regimes"), ("astig", "astigmatism magnitude"),
                  ("specimen", "specimen type"), ("imperf", "imaging imperfections")):
    if ds in S["stress"]:
        d = S["stress"][ds]
        groups = [g for g in next(iter(d.values())) if g != "all"]
        if ds == "specimen":   # 30 type x dose groups: show the noisy (dose 200) groups only, sorted, for readability
            groups = sorted(g for g in groups if g.endswith("@ 200"))
        fig, ax = plt.subplots(figsize=(min(16, max(8, 0.45 * len(groups) * len(d))), 4.8))
        bars(ax, groups, d, f"stress test: {title} (independent truth)" + (" - dose 200 e/px" if ds == "specimen" else ""))
        ax.set_ylim(0, 102)
        plt.tight_layout(); plt.savefig(FIG / f"stress_{ds}.png", dpi=120); plt.close()
if S["independent_diffraction"]:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    d = {m: {k.split("| ")[-1]: v for k, v in o.items() if k.startswith("strong signal | L_mm") or k == "strong signal"} for m, o in S["independent_diffraction"].items()}
    groups = ["strong signal"] + sorted([g for g in next(iter(d.values())) if g.startswith("L_mm")], key=lambda s: int(s.split("=")[1]))
    bars(ax, groups, d, "Part B on independent patterns with a detectable crystal (95 % CI)")
    ax.set_ylim(50, 101)
    plt.tight_layout(); plt.savefig(FIG / "diff_test_by_L.png", dpi=120); plt.close()
print(json.dumps({k: (v if k != "stress" else list(v)) for k, v in S.items() if k in ("independent_ctf", "agreement_challenge", "stress")}, indent=1, default=float)[:6000])
