"""Where do the methods fail? Errors vs dose, defocus, astigmatism; reference-fitter bias. -> report/*.png, report/analysis.json"""
import csv, json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth"))
from score_analysis import case_score
rd = lambda p: {r["case"]: r for r in csv.DictReader(open(ROOT / p))}
twin, blind, ref = rd("runs/twin_ctf.csv"), rd("runs/blind_ctf_challenge.csv"), rd("runs/ref_predictions.csv")
cases = sorted(twin)
out = {}
def errs(P):
    E = []
    for c in cases:
        t, p = twin[c], P[c]
        da = abs((float(p["astigmatism_deg"]) - float(t["astigmatism_deg"]) + 90) % 180 - 90)
        E.append(dict(case=c, dose=t["dose"], df=float(t["defocus_nm"]), A=float(t["astigmatism_nm"]),
                      edf=float(p["defocus_nm"]) - float(t["defocus_nm"]), eA=float(p["astigmatism_nm"]) - float(t["astigmatism_nm"]), eang=da,
                      score=case_score({k: str(v) for k, v in p.items()}, {k: t[k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")})))
    return E
for name, P in [("reference", ref), ("blind", blind)]:
    E = errs(P); edf = np.array([e["edf"] for e in E]); eA = np.array([e["eA"] for e in E])
    good = np.abs(edf) < 10
    out[name] = dict(df_bias_nm=round(float(np.median(edf)), 2), df_mad_nm=round(float(np.median(np.abs(edf - np.median(edf)))), 2),
                     A_bias_nm=round(float(np.median(eA)), 2), n_gross_df_fail=int((~good).sum()),
                     gross_failures=[(e["case"], e["dose"], round(e["df"], 1), round(e["A"], 1), round(e["edf"], 1), round(e["eA"], 1)) for e, g in zip(E, good) if not g],
                     low_score_cases=[(e["case"], e["dose"], round(e["df"], 1), round(e["A"], 1), round(e["edf"], 2), round(e["eA"], 2), round(e["eang"], 1), round(e["score"], 1)) for e in E if e["score"] < 80])
    out[name]["E"] = E
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
col = {"50": "#d1495b", "200": "#edae49", "1000": "#00798c", "noise-free": "#30638e"}
for i, (name, mk) in enumerate([("reference", "o"), ("blind", "s")]):
    E = out[name]["E"]
    for d in col:
        x = [e["df"] for e in E if e["dose"] == d]; y = [e["edf"] for e in E if e["dose"] == d]
        ax[i].scatter(x, np.clip(y, -20, 20), c=col[d], marker=mk, label=f"{d} e/px", s=28)
    ax[i].axhspan(-5, 5, color="0.9", zorder=-1); ax[i].axhline(0, color="k", lw=.6)
    ax[i].set(xlabel="true defocus (nm)", ylabel="defocus error (nm, clipped ±20)", title=f"{name} fitter, part A (truth = twin fit)")
    ax[i].legend(fontsize=8)
for name, mk in [("reference", "o"), ("blind", "s")]:
    E = out[name]["E"]
    ax[2].scatter([e["A"] for e in E], np.clip([e["eA"] for e in E], -15, 15), marker=mk, label=name, s=24, alpha=.8)
ax[2].axhspan(-3, 3, color="0.9", zorder=-1); ax[2].axhline(0, color="k", lw=.6)
ax[2].set(xlabel="true astigmatism (nm)", ylabel="astigmatism error (nm, clipped ±15)", title="astigmatism error"); ax[2].legend()
plt.tight_layout(); plt.savefig(ROOT / "report/ctf_errors_challenge.png", dpi=110)
# validation (held-out fields): blind vs reference, by dose
V = {}
for name, p in [("reference", "runs/val_ref.csv"), ("blind", "runs/val_blind_v2.csv")]:
    R = list(csv.DictReader(open(ROOT / p)))
    b = json.load(open(ROOT / "runs/blind_bias.json"))["df_bias_nm"] if name == "blind" else 0
    by = {}
    for r in R:
        pr = dict(defocus_nm=str(float(r["defocus_nm"]) - b), astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])
        tr = dict(defocus_nm=r["true_df"], astigmatism_nm=r["true_A"], astigmatism_deg=r["true_ang"])
        by.setdefault(r["dose"], []).append(case_score(pr, tr))
    V[name] = {k: round(float(np.mean(v)), 1) for k, v in by.items()} | {"all": round(float(np.mean(sum(by.values(), []))), 1)}
out["validation_heldout_fields"] = V
for k in ("reference", "blind"): out[k].pop("E")
json.dump(out, open(ROOT / "report/analysis.json", "w"), indent=1)
print(json.dumps(out, indent=1))
