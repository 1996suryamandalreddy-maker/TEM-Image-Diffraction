"""V3 diffraction evaluation with the FROZEN choice (results/v3/diff/frozen_choice.json, written before this runs).

Sets (identical rows for every method; paired comparisons by independent parent group):
  regression  V2-archive TEST split (V2's errors informed V3's design: a regression benchmark, not independent)
  fresh       V3 fresh parents (new seeds, never used for selection or calibration): the independent evaluation
Methods: V2 (unchanged code), V3 frozen (+ its calibration), V1 (optional, only if TEMCTF_V1 points to V1's solution).
Reports: official score, accuracy, confusion, per family / L / dose / deployable quality, paired cluster-bootstrap
differences, reliability (bins, ECE), Brier, accuracy vs coverage, confident errors by class, lattice errors and
interval coverage (denominator, missing intervals, by material / quality / L), runtime.
The V2 retrospective 'strong subset' (selected with truth and clean simulation data) is reported for the regression set
only, labelled as a retrospective diagnostic.
Writes results/v3/diff/evaluation.json and figures/v3_diff_*.png.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import config, diffbench3 as B, provenance as pv, stats

OUT = config.RESULTS / "v3" / "diff"
NAMES = ["au", "si", "sto"]


def correct(R):
    return np.array([r["pred_specimen"] == r["specimen"] for r in R])


def summarize(R, v3=False):
    ok = correct(R)
    sc = np.array([float(r["score"]) for r in R])
    g = [r["group"] for r in R]
    conf = defaultdict(Counter)
    for r in R:
        conf[r["specimen"]][r["pred_specimen"]] += 1
    out = dict(n=len(R), n_groups=len(set(g)), accuracy=round(float(ok.mean()), 4), accuracy_ci=stats.cluster_ci(ok, g)["ci"],
               score=round(float(sc.mean()), 3), score_ci=stats.cluster_ci(sc, g)["ci"],
               confusion={k: dict(v) for k, v in sorted(conf.items())},
               sec_mean=round(float(np.mean([float(r["sec"]) for r in R])), 3))
    # rows with NO spot evidence (all class probabilities equal): V2 and the first V3 run returned 'au' there by list
    # order. Reported separately; 'accuracy_with_evidence' excludes them.
    noev = np.array([float(r.get("pred_prob") or 0) < 0.34 or r.get("pred_material_source", "spots") not in ("spots", "spots (lower contrast threshold)") for r in R])
    out["no_spot_evidence"] = dict(n=int(noev.sum()), true_class=dict(Counter(r["specimen"] for r, m in zip(R, noev) if m)),
                                   predicted=dict(Counter(r["pred_specimen"] for r, m in zip(R, noev) if m)),
                                   accuracy=round(float(ok[noev].mean()), 3) if noev.any() else None)
    out["accuracy_with_evidence"] = round(float(ok[~noev].mean()), 4) if (~noev).any() else None
    out["score_with_evidence"] = round(float(sc[~noev].mean()), 3) if (~noev).any() else None
    for by in ("family", "L_mm", "dose", "kind"):
        if R and R[0].get(by, "") != "":
            out[f"by_{by}"] = {k: dict(n=int(m.sum()), acc=round(float(ok[m].mean()), 3), score=round(float(sc[m].mean()), 2))
                               for k in sorted({r[by] for r in R}) for m in [np.array([r[by] == k for r in R])]}
    # lattice error on correctly identified rows
    e = np.array([float(r["pred_a_A"]) - float(r["a_A"]) for r in R])
    s = np.array([float(r["pred_sigma_a"]) if r["pred_sigma_a"] not in ("", "nan") else np.nan for r in R])
    v = ok & np.isfinite(s) & (s > 0)
    out["lattice"] = dict(n_correct=int(ok.sum()), n_with_sigma=int(v.sum()), n_missing_sigma=int((ok & ~v).sum()),
                          mae_A=round(float(np.abs(e[ok]).mean()), 5) if ok.any() else None,
                          median_abs_A=round(float(np.median(np.abs(e[ok]))), 5) if ok.any() else None,
                          within_0p02=round(float((np.abs(e[ok]) < 0.02).mean()), 3) if ok.any() else None,
                          cov68=round(float((np.abs(e[v]) < s[v]).mean()), 3) if v.any() else None,
                          cov95=round(float((np.abs(e[v]) < 1.96 * s[v]).mean()), 3) if v.any() else None,
                          cov95_of_all_rows=round(float((v & (np.abs(e) < 1.96 * np.nan_to_num(s, nan=0))).mean()), 3))
    cov = {}
    for sp in NAMES:
        m = v & np.array([r["specimen"] == sp for r in R])
        cov[sp] = dict(n=int(m.sum()), cov95=round(float((np.abs(e[m]) < 1.96 * s[m]).mean()), 3) if m.any() else None,
                       bias=round(float(np.median(e[m])), 5) if m.any() else None)
    out["lattice"]["by_material"] = cov
    out["lattice"]["by_L"] = {L: dict(n=int(m.sum()), cov95=round(float((np.abs(e[m]) < 1.96 * s[m]).mean()), 3) if m.any() else None,
                                       mae=round(float(np.abs(e[m]).mean()), 5) if m.any() else None)
                              for L in sorted({r["L_mm"] for r in R}, key=float) for m in [v & np.array([r["L_mm"] == L for r in R])]}
    if v3:
        p = np.array([[float(r[f"pred_p_{sp}"]) for sp in NAMES] for r in R])
        y = np.array([NAMES.index(r["specimen"]) for r in R])
        cf = p.max(1)
        rel, ece = stats.reliability(cf, ok)
        out["confidence"] = dict(brier=round(stats.brier(p, y), 4), ece=round(ece, 4), reliability=rel,
                                 accuracy_vs_coverage=stats.accuracy_vs_coverage(cf, ok),
                                 confident_ge_090=dict(n=int((cf >= 0.9).sum()), correct=int(ok[cf >= 0.9].sum()),
                                                       errors_by_true_class=dict(Counter(r["specimen"] for r, c, o in zip(R, cf, ok) if c >= 0.9 and not o))))
        q = np.array([r["pred_quality"] for r in R])
        out["by_quality"] = {k: dict(n=int((q == k).sum()), acc=round(float(ok[q == k].mean()), 3), score=round(float(np.array([float(r['score']) for r in R])[q == k].mean()), 2))
                             for k in ("good", "weak", "none") if (q == k).any()}
        out["lattice"]["by_quality"] = {k: dict(n=int((v & (q == k)).sum()), cov95=round(float((np.abs(e[v & (q == k)]) < 1.96 * s[v & (q == k)]).mean()), 3))
                                        for k in ("good", "weak", "none") if (v & (q == k)).any()}
    else:
        p = np.array([[float(r.get(f"pred_p_{sp}", "nan") or "nan") for sp in NAMES] for r in R])
        if np.isfinite(p).all():
            cf = p.max(1)
            out["confidence"] = dict(confident_ge_090=dict(n=int((cf >= 0.9).sum()), correct=int(ok[cf >= 0.9].sum())),
                                     brier=round(stats.brier(p, np.array([NAMES.index(r["specimen"]) for r in R])), 4),
                                     ece=round(stats.reliability(cf, ok)[1], 4))
    return out


def paired(A, Bm):
    a = {r["case"]: r for r in A}
    rows = [(a[r["case"]], r) for r in Bm if r["case"] in a]
    g = [x["group"] for x, _ in rows]
    return dict(score=stats.paired_cluster([float(x["score"]) for x, _ in rows], [float(y["score"]) for _, y in rows], g),
                accuracy=stats.paired_cluster([x["pred_specimen"] == x["specimen"] for x, _ in rows],
                                              [y["pred_specimen"] == y["specimen"] for _, y in rows], g))


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key in zip(axs, ("regression", "fresh")):
        rel = res[key]["v3"]["confidence"]["reliability"]
        ax.plot([0, 1], [0, 1], ":", color="gray")
        ax.plot([b["mean_conf"] for b in rel], [b["accuracy"] for b in rel], "o-", color="#1f77b4")
        for b in rel:
            ax.annotate(str(b["n"]), (b["mean_conf"], b["accuracy"]), fontsize=7, xytext=(3, -9), textcoords="offset points")
        ax.set_xlabel("stated confidence (max class probability)"); ax.set_ylabel("observed accuracy")
        ax.set_title(f"{key}: Brier {res[key]['v3']['confidence']['brier']:.3f}, ECE {res[key]['v3']['confidence']['ece']:.3f}")
        ax.set_xlim(0.3, 1.01); ax.set_ylim(0.0, 1.02)
    fig.tight_layout(); fig.savefig(config.FIG / "v3_diff_reliability.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fams = list(res["fresh"]["v3"]["by_family"])
    x = np.arange(len(fams))
    for i, m in enumerate(("v2", "v3")):
        ax.bar(x + (i - 0.5) * 0.38, [res["fresh"][m]["by_family"][f]["acc"] for f in fams], 0.38, label={"v2": "V2", "v3": "V3"}[m])
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=20); ax.set_ylabel("identification accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("Fresh independent parents: accuracy by specimen family"); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(config.FIG / "v3_diff_fresh_by_family.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    fz = OUT / "frozen_choice.json"
    if not fz.exists():
        sys.exit("frozen_choice.json missing: freeze the method choice (scripts/v3_11_diff_select.py) before evaluating")
    froz = json.load(open(fz))
    cal = json.load(open(OUT / "calibration.json"))
    res = dict(frozen_choice=froz, frozen_choice_sha256=pv.sha256_file(fz), calibration_sha256=pv.sha256_file(OUT / "calibration.json"))
    sets = {"regression": ("v2archive", "test"), "fresh": ("v3", "fresh")}
    runs = {}
    for key, (ds, sp) in sets.items():
        runs[key] = {"v2": B.run("v2", ds, sp, tag="eval_v2"), "v3": B.run("v3", ds, sp, tag="eval_v3", opts=froz["opts"], cal=cal)}
        res[key] = {m: summarize(R, v3=(m == "v3")) for m, R in runs[key].items()}
        res[key]["paired_v3_minus_v2"] = paired(runs[key]["v2"], runs[key]["v3"])
    # retrospective strong subset of the regression set (selected with truth + clean simulation: diagnostic only)
    sig = json.load(open(config.RESULTS / "diff_field_signal.json"))
    strong = lambda r: sig[r["field"]]["C"] > 1000 or sig[r["field"]]["C_over_ref"] >= 2.5
    res["regression"]["retrospective_strong_subset"] = {m: summarize([r for r in R if strong(r)]) for m, R in runs["regression"].items()}
    # old claim: V2 had 1100/1100 correct at p >= 0.9 on the archived test set
    v2r = runs["regression"]["v2"]
    p2 = np.array([float(r["pred_prob"]) for r in v2r]); ok2 = correct(v2r)
    res["regression"]["v2_claim_1100_of_1100"] = dict(n=int((p2 >= 0.9).sum()), correct=int(ok2[p2 >= 0.9].sum()))
    pv.write_json(OUT / "evaluation.json", res)
    figures(res)
    for key in sets:
        print(key, {m: (res[key][m]["accuracy"], res[key][m]["score"], res[key][m]["confusion"]) for m in ("v2", "v3")})
        print("  paired V3-V2 score", res[key]["paired_v3_minus_v2"]["score"])
