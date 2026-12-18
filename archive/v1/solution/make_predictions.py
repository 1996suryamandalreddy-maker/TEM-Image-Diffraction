"""Assemble submission files from the fit results.

    submissions/predictions_twin.csv   analysis-by-synthesis (part A twin_fit, part B twin_diff)   <- primary
    submissions/predictions_blind.csv  blind methods (part A blind_ctf + twin-calibrated bias, part B blind_diff)
    submissions/predictions_ref.csv    TEM-view's reference fitter (part A only), for comparison

Then scores the blind and reference predictions against the twin fits as a pseudo-truth (the twin fit is accurate
to ~0.05 nm on simulated data, far inside the 5/3 nm tolerances), with the official scorer.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CH = ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth"
OUT = ROOT / "submissions"
OUT.mkdir(exist_ok=True)
COLS = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]


def rd(p):
    return list(csv.DictReader(open(p))) if Path(p).exists() else []


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLS})
    return OUT / name


def fmt_ctf(r, nd=2):
    return dict(case=r["case"], defocus_nm=round(float(r["defocus_nm"]), nd), astigmatism_nm=round(float(r["astigmatism_nm"]), nd),
                astigmatism_deg=round(float(r["astigmatism_deg"]) % 180, nd))


def fmt_diff(r):
    return dict(case=r["case"], specimen=r["specimen"], a_A=round(float(r["a_A"]), 4))


def main():
    twin = [fmt_ctf(r, 3) for r in rd(ROOT / "runs/twin_ctf.csv")] + [fmt_diff(r) for r in rd(ROOT / "runs/twin_diff.csv")]
    files = {"twin": write("predictions_twin.csv", twin)}
    blind = [fmt_ctf(r) for r in rd(ROOT / "runs/blind_ctf_challenge.csv")] + [fmt_diff(r) for r in rd(ROOT / "runs/blind_diff.csv")]
    if blind:
        files["blind"] = write("predictions_blind.csv", blind)
    ref = [fmt_ctf(r, 1) for r in rd(ROOT / "runs/ref_predictions.csv")]
    files["ref"] = write("predictions_ref.csv", ref)
    # pseudo-truth from the twin fits
    pt = write("../runs/pseudo_truth.csv", twin)
    res = {}
    for k, f in files.items():
        o = subprocess.run([sys.executable, str(CH / "score_analysis.py"), str(f), str(pt), "--by-dose", str(CH / "data/cases.csv")],
                           capture_output=True, text=True)
        res[k] = json.loads(o.stdout) if o.returncode == 0 else o.stderr
    print(json.dumps(res, indent=1))
    json.dump(res, open(ROOT / "runs/scores_vs_twin.json", "w"), indent=1)


if __name__ == "__main__":
    main()
