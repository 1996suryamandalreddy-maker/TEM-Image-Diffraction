"""Compare stage positions with fixed blind lens estimates, then check twin residuals."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from twin_model import TwinTEM

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = ROOT.parents[1] / "external/kit/challenges/03-analysis-ground-truth/data"
REPORT = ROOT / "report"


def read_rows(name):
    with (RUNS / name).open() as f:
        return {row["case"]: row for row in csv.DictReader(f)}


def settings(row):
    return [float(row[k]) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")]


def check():
    blind = read_rows("blind_ctf_challenge.csv")
    twin = read_rows("twin_ctf.csv")
    fields = {}
    for path in sorted((RUNS / "val_fields").glob("exit_*.json")) + sorted(RUNS.glob("verify_stage_*.json")):
        position = tuple(json.loads(path.read_text())["stage_nm"])
        fields[position] = TwinTEM(path)
    origin = fields[0, 0]
    np.testing.assert_array_equal(origin.EX, TwinTEM().EX)
    rows = []
    for path in sorted((DATA / "ctf").glob("ctf-*.npz")):
        case = path.stem
        with np.load(path) as archive:
            assert archive.files == ["image"]
            y = archive["image"].astype(float)
        optics = settings(blind[case])
        corr = {}
        for pos, model in fields.items():
            predicted = model.image(*optics)
            corr[pos] = np.corrcoef(y.ravel(), predicted.ravel())[0, 1]
        alternative = max((pos for pos in fields if pos != (0, 0)), key=corr.get)
        dose = twin[case]["dose"]
        fit = origin.image(*settings(twin[case]))
        cross = np.fft.ifft2(np.fft.fft2(y-y.mean()) * np.fft.fft2(fit-fit.mean()).conj()).real
        dy, dx = np.unravel_index(np.argmax(cross), cross.shape)
        row = dict(case=case, dose=dose, blind_origin_r=corr[0,0],
                   best_other_stage_nm=str(alternative), best_other_r=corr[alternative],
                   twin_peak_dx_px=(dx+112)%224-112, twin_peak_dy_px=(dy+112)%224-112)
        if dose == "noise-free":
            row["max_abs_error"] = np.max(np.abs(y-fit))
        else:
            mu = fit * y.sum() / fit.sum()
            row["mean_squared_standardized_residual"] = np.mean((y-mu)**2/mu)
        row.update({f"r_{x}_{z}_nm": value for (x,z), value in corr.items()})
        rows.append(row)
    with (REPORT / "stage_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(len(fields), len(rows), sum(r["blind_origin_r"] > r["best_other_r"] for r in rows))
    print("Shifts", set((r["twin_peak_dx_px"],r["twin_peak_dy_px"]) for r in rows))
    for key in ("blind_origin_r","best_other_r","max_abs_error","mean_squared_standardized_residual"):
        values = [r[key] for r in rows if key in r]
        print(key, min(values), max(values))
    print(rows[0])
    print(rows[45])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for key, label, color, marker in [
        ("blind_origin_r", "Default stage (0, 0)", "#00746a", "o"),
        ("best_other_r", "Best of nine other positions", "#ba4c14", "s")
    ]:
        ax.scatter(range(len(rows)), [r[key] for r in rows], label=label, color=color, marker=marker, s=22)
    for x in [14.5, 29.5, 44.5]:
        ax.axvline(x, color="#cbd5df", lw=1)
    for x, label in zip([7,22,37,52], ["50 e⁻/pixel","200 e⁻/pixel","1,000 e⁻/pixel","Noise-free"]):
        ax.text(x, 1.09, label, ha="center", color="#23394c")
    ax.set(xlim=(-1,60), ylim=(-.1,1.17), xlabel="Challenge image number", ylabel="Pixel correlation", xticks=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 59])
    ax.set_title("Which stage position reproduces each image?", loc="left", weight="bold", pad=12)
    ax.legend(loc="center", frameon=False)
    ax.spines[["right","top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT / "stage_check.png", dpi=150)


if __name__ == "__main__":
    check()
