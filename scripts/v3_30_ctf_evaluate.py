"""V3 CTF selection and evaluation (official case score; groups = independent specimen fields).

    python scripts/v3_30_ctf_evaluate.py select   # VALIDATION only: imperf_val (degradations on V2 val fields) and the
                                                  # clean V2 val set; freezes results/v3/ctf/frozen_choice.json
    python scripts/v3_30_ctf_evaluate.py fresh    # after freezing: ctf_fresh + imperf_fresh (8 new fields, new seeds),
                                                  # old TEST (regression), wrong-field and noise-only controls
Selection rule (fixed before looking at fresh data): among the hybrid_v3 switch settings, the highest mean imperf_val
score whose clean-val mean is not more than 0.05 points below the V2 hybrid; if none qualifies, the V2 hybrid stays.
Outputs results/v3/ctf/evaluation.json and figures/v3_ctf_*.png.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from temctf import bench, config, provenance as pv, stats

OUT = config.RESULTS / "v3" / "ctf"
BENCH = OUT / "bench"
W = config.WORKERS
CANDS = {"hv3_reg": {"register": True, "blur": False}, "hv3_blur": {"register": False, "blur": True},
         "hv3_both": {"register": True, "blur": True}}


def run(method, ds, tag=None, opts=None, every=1):
    name = (tag or method) + ("" if every == 1 else f"_every{every}")
    return bench.run(method, ds, workers=W, threads=1, opts=opts, tag=name, every=every, out=BENCH)


def sc(R):
    return np.array([float(r["score"]) for r in R])


def by(R, key):
    d = defaultdict(list)
    for r in R:
        d[r[key]].append(float(r["score"]))
    return {k: dict(n=len(v), score=round(float(np.mean(v)), 3), p10=round(float(np.percentile(v, 10)), 2),
                    min=round(float(np.min(v)), 2), fail_lt50=int(sum(x < 50 for x in v))) for k, v in sorted(d.items())}


def paired(A, B):
    a = {r["case"]: r for r in A}
    rows = [(a[r["case"]], r) for r in B if r["case"] in a]
    return stats.paired_cluster([float(x["score"]) for x, _ in rows], [float(y["score"]) for _, y in rows], [x["field"] for x, _ in rows])


def routes(R):
    return dict(Counter(r.get("selected", "blind") or "blind" for r in R))


def regimes(R):
    """Operating regimes defined by the TRUE settings (for reporting only)."""
    def f(r):
        df, A = float(r["true_df"]), float(r["true_A"])
        out = []
        if abs(df) < 25: out.append("near focus |df|<25 nm")
        if df > 0: out.append("overfocus df>0")
        if A > 30: out.append("large A>30 nm")
        if A < 1.5: out.append("small A<1.5 nm (axis ill-defined)")
        if r["dose"] == "noise-free": out.append("noise-free")
        return out or ["typical"]
    d = defaultdict(list)
    for r in R:
        for k in f(r):
            d[k].append(float(r["score"]))
    return {k: dict(n=len(v), score=round(float(np.mean(v)), 3), min=round(float(np.min(v)), 2)) for k, v in sorted(d.items())}


def reliability_flag(R):
    """Scores the V3 reliability flag (temctf/post/reliability.py) recomputed from the recorded columns."""
    from temctf.post import reliability
    rel = np.array([reliability.ctf_reliable(r)[0] for r in R])
    s = sc(R)
    bad = s < 50
    return dict(n_unreliable=int((~rel).sum()), mean_score_reliable=round(float(s[rel].mean()), 3) if rel.any() else None,
                mean_score_unreliable=round(float(s[~rel].mean()), 3) if (~rel).any() else None,
                failures_lt50=int(bad.sum()), failures_flagged=int((bad & ~rel).sum()),
                good_flagged=int((~bad & ~rel).sum()))


def select():
    res = {"imperf_val": {}, "val": {}}
    # every 2nd imperf_val row (4 per degradation, 2 val fields each): the V2 hybrid needs up to ~1 h per drifted image
    base = {"v2_blind": run("v2_blind", "imperf_val", every=2), "hybrid": run("hybrid", "imperf_val", every=2)}
    base.update({t: run("hybrid_v3", "imperf_val", t, o, every=2) for t, o in CANDS.items()})
    clean = {"hybrid": run("hybrid", "val", every=2)}
    clean.update({t: run("hybrid_v3", "val", t, o, every=2) for t, o in CANDS.items()})
    for k, R in base.items():
        res["imperf_val"][k] = dict(score=round(float(sc(R).mean()), 3), by_group=by(R, "group"), routes=routes(R),
                                    sec=round(float(np.mean([float(r["sec"] or 0) for r in R])), 2))
    for k, R in clean.items():
        res["val"][k] = dict(score=round(float(sc(R).mean()), 3), routes=routes(R), min=round(float(sc(R).min()), 2))
    ok = [t for t in CANDS if res["val"][t]["score"] >= res["val"]["hybrid"]["score"] - 0.05]
    best = max(ok, key=lambda t: res["imperf_val"][t]["score"]) if ok else None
    if best and res["imperf_val"][best]["score"] <= res["imperf_val"]["hybrid"]["score"]:
        best = None
    froz = dict(method="hybrid_v3" if best else "hybrid", tag=best or "hybrid", opts=CANDS.get(best, {}),
                rule="max imperf_val score subject to clean val >= V2 hybrid - 0.05; must beat V2 hybrid on imperf_val",
                selection=res, note="frozen before any fresh-field scoring")
    pv.write_json(OUT / "frozen_choice.json", froz)
    for k in base:
        print(f"{k:<10} imperf_val {res['imperf_val'][k]['score']:7.3f}  routes {res['imperf_val'][k]['routes']}")
    for k in clean:
        print(f"{k:<10} val        {res['val'][k]['score']:7.3f}  min {res['val'][k]['min']}")
    print("FROZEN:", froz["tag"], froz["opts"])


def fresh():
    froz = json.load(open(OUT / "frozen_choice.json"))
    m3, t3, o3 = froz["method"], froz["tag"], froz["opts"]
    res = dict(frozen_choice=dict((k, froz[k]) for k in ("method", "tag", "opts")), frozen_sha256=pv.sha256_file(OUT / "frozen_choice.json"))
    sets = {}
    for ds in ("ctf_fresh", "imperf_fresh", "test"):
        sets[ds] = {"v2_blind": run("v2_blind", ds), "hybrid": run("hybrid", ds)}
        if m3 == "hybrid_v3":
            sets[ds]["v3"] = run(m3, ds, t3 + "_frozen", o3)
        else:
            sets[ds]["v3"] = sets[ds]["hybrid"]
    # controls: the analyst hands the twin the WRONG specimen field (every 2nd fresh row)
    wf = {"hybrid": run("hybrid", "ctf_fresh", "hybrid_wrongfield", {"wrong_field": True}, every=2)}
    if m3 == "hybrid_v3":
        wf["v3"] = run(m3, "ctf_fresh", t3 + "_wrongfield", dict(o3, wrong_field=True), every=2)
    # optional ML accelerator re-check on the FRESH fields (the CNN never saw them); skipped if torch is missing
    try:
        if not (config.RESULTS / "ml/cnn_ctf.pt").is_file():
            raise ImportError("Optional weights missing")
        import torch  # noqa: F401
        ml = run("v2_blind", "ctf_fresh", "v2_blind_ml", {"ml_guided": True})
        bl = sets["ctf_fresh"]["v2_blind"]
        res["ml_recheck"] = dict(n=len(ml), score_ml=round(float(sc(ml).mean()), 3), score_blind=round(float(sc(bl).mean()), 3),
                                 paired_ml_minus_blind=paired(bl, ml),
                                 sec_ml=round(float(np.mean([float(r["sec"] or 0) for r in ml])), 2),
                                 sec_blind=round(float(np.mean([float(r["sec"] or 0) for r in bl])), 2),
                                 note="seconds measured under parallel load (relative only)")
    except ImportError:
        res["ml_recheck"] = "torch or weights unavailable: optional ML branch not tested"
    for ds, M in sets.items():
        res[ds] = {}
        for k, R in M.items():
            s = sc(R)
            res[ds][k] = dict(n=len(R), n_fields=len({r["field"] for r in R}), score=round(float(s.mean()), 3),
                              score_ci=stats.cluster_ci(s, [r["field"] for r in R])["ci"], routes=routes(R),
                              by_group=by(R, "group"), regimes=regimes(R),
                              sec=round(float(np.mean([float(r["sec"] or 0) for r in R])), 2),
                              worst=[dict(case=r["case"], group=r["group"], score=r["score"], true=(r["true_df"], r["true_A"], r["true_ang"]),
                                          est=(r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"]), route=r.get("selected", "blind"))
                                     for r in sorted(R, key=lambda r: float(r["score"]))[:5]])
            if k == "v3" and m3 == "hybrid_v3":
                res[ds][k]["reliable_flag"] = reliability_flag(R)
        res[ds]["paired_v3_minus_hybrid"] = paired(M["hybrid"], M["v3"])
        res[ds]["paired_v3_minus_blind"] = paired(M["v2_blind"], M["v3"])
    res["wrong_field"] = {k: dict(n=len(R), score=round(float(sc(R).mean()), 3), routes=routes(R),
                                  false_twin_accept=int(sum((r.get("selected") == "twin") for r in R)),
                                  false_accept_bad=int(sum((r.get("selected") == "twin") and float(r["score"]) < 90 for r in R)))
                          for k, R in wf.items()}
    pv.write_json(OUT / "evaluation.json", res)
    figures(res, sets)
    for ds in sets:
        print(ds, {k: (res[ds][k]["score"], res[ds][k]["routes"]) for k in sets[ds]})
        print("  paired v3-hybrid", res[ds]["paired_v3_minus_hybrid"])
    print("wrong field", res["wrong_field"])


def figures(res, sets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = list(res["imperf_fresh"]["v3"]["by_group"])
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for i, (k, lab) in enumerate((("v2_blind", "V2 blind"), ("hybrid", "V2 hybrid"), ("v3", "V3 hybrid"))):
        ax.bar(x + (i - 1) * 0.27, [res["imperf_fresh"][k]["by_group"][gg]["score"] for gg in g], 0.27, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(g, rotation=35, ha="right"); ax.set_ylabel("mean official CTF score")
    ax.set_ylim(0, 102); ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0)); ax.set_title("Fresh fields, imaging imperfections (8 cases per bar)")
    fig.tight_layout(); fig.savefig(config.FIG / "v3_ctf_imperf_fresh.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    {"select": select, "fresh": fresh}[sys.argv[1]]()
