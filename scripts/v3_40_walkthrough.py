"""Illustrated walkthrough of one CTF case (ctf-000) and one diffraction case (diff-001), plus diagnostic patterns.

Writes report/walkthrough/*.png and report/walkthrough/WALKTHROUGH.md; every number in the text is computed here.
Challenge cases have no truth on this machine: nothing below is an accuracy claim. The labelled Au->STO error comes
from the V2-archive TEST split (simulated, truth known) via the V3 diffraction evaluation.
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
from temctf import config, diff3, diffraction as D, physics, provenance as pv
from temctf.physics import polar_to_cart

OUT = config.V3 / "report" / "walkthrough"
OUT.mkdir(parents=True, exist_ok=True)
CASES = {c["case"]: c for c in csv.DictReader(open(config.CASES_CSV))}
LAM = physics.wavelength_A(200.0)
DCAL = config.RESULTS / "v3/diff/calibration.json"
DFRZ = config.RESULTS / "v3/diff/frozen_choice.json"
CFRZ = config.RESULTS / "v3/ctf/frozen_choice.json"
txt = []


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return name


def load(case):
    z = np.load(config.DATA / CASES[case]["file"])
    return z[z.files[0]].astype(float)


# ============================================================== CTF: ctf-000
def ctf_part():
    from temctf import datasets, methods
    from temctf.twin import poisson_deviance_per_px
    c = CASES["ctf-000"]
    img = load("ctf-000")
    dose = c["counts_per_px"]
    froz = json.load(open(CFRZ)) if CFRZ.exists() else dict(method="hybrid", opts={})
    M = methods.get(froz["method"], **froz.get("opts", {}))
    r = M(img, {"field": "ch_0_0", "dose": dose, "case": "ctf-000"})
    blind = methods.V2Blind()
    b = blind(img, {"field": None})
    # 1 the image and its FFT
    F = np.fft.fftshift(np.abs(np.fft.fft2(img - img.mean())) ** 2)
    n = img.shape[0]
    k1 = np.fft.fftshift(np.fft.fftfreq(n, config.PIXEL_A))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title(f"ctf-000: recorded image ({n}x{n} px, {config.PIXEL_A:.4f} Å/px,\n"
                                                   f"mean {img.mean():.1f} counts/px)"); ax[0].axis("off")
    ext = [k1[0], k1[-1], k1[-1], k1[0]]
    ax[1].imshow(np.log1p(F / np.median(F)), cmap="viridis", extent=ext); ax[1].set_title("single FFT power spectrum (log):\nThon rings buried in shot noise")
    ax[1].set_xlabel("k_x (1/Å)"); ax[1].set_ylabel("k_y (1/Å)")
    f1 = save(fig, "ctf000_1_image_fft.png")
    # 2 Welch spectrum vs fitted model
    Pm, Mm = blind.B.model_spectrum_2d(img, b["raw_defocus_nm"], b["astigmatism_nm"], b["astigmatism_deg"])
    comb = np.where(np.indices(Pm.shape)[1] < Pm.shape[1] // 2, np.log(Pm), np.log(Mm))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    ax[0].imshow(comb, cmap="viridis"); ax[0].set_title("Welch-averaged spectrum (left half) |\nblind model at the fitted optics (right half)"); ax[0].axis("off")
    kk = np.linspace(0.02, 0.62, 800)
    for phi, lab in ((np.radians(b["astigmatism_deg"]), "along astig. axis"), (np.radians(b["astigmatism_deg"] + 90), "perpendicular")):
        # effective defocus along a direction: df + A cos 2(phi - axis) (nm); chi = pi lam k^2 df + pi/2 Cs lam^3 k^4
        dfe = b["defocus_nm"] + (b["astigmatism_nm"] if "along" in lab else -b["astigmatism_nm"])
        chi = np.pi * LAM * kk**2 * dfe * 10 + 0.5 * np.pi * config.CS_MM * 1e7 * LAM**3 * kk**4
        ax[1].plot(kk, np.sin(chi) ** 2, lw=1, label=f"sin²χ {lab} (Δf_eff = {dfe:.1f} nm)")
    ax[1].set_xlabel("spatial frequency k (1/Å)"); ax[1].set_ylabel("CTF² (lens only)"); ax[1].legend(fontsize=7, loc="lower right")
    ax[1].set_title("predicted lens transfer function (no specimen, no noise)")
    f2 = save(fig, "ctf000_2_welch_model_ctf.png")
    # 3 candidate twin images and the fit criterion
    Fd = datasets.field("ch_0_0")
    Fd.set_mtf(0, 0, 0)
    cands = [("final", r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"]),
             ("defocus +5 nm", r["defocus_nm"] + 5, r["astigmatism_nm"], r["astigmatism_deg"]),
             ("axis +45°", r["defocus_nm"], r["astigmatism_nm"], (r["astigmatism_deg"] + 45) % 180),
             ("no astigmatism", r["defocus_nm"], 0.0, 0.0)]
    tx, ty = float(r.get("fit_shift_x_A", 0) or 0), float(r.get("fit_shift_y_A", 0) or 0)
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    devs = []
    for j, (lab, df_, A_, an_) in enumerate(cands):
        I = Fd.image(df_, *polar_to_cart(A_, an_), tx, ty)
        s = img.sum() / I.sum()
        dev = poisson_deviance_per_px(I, img)
        devs.append((lab, round(df_, 2), round(A_, 2), round(an_, 1), round(dev, 4)))
        ax[0, j].imshow(I[:128, :128], cmap="gray"); ax[0, j].set_title(f"twin: {lab}\nΔf {df_:.1f}, A {A_:.1f} nm, {an_:.0f}°", fontsize=9); ax[0, j].axis("off")
        res = (img - s * I) / np.sqrt(np.maximum(s * I, 1e-9))
        ax[1, j].imshow(res[:128, :128], cmap="RdBu", vmin=-4, vmax=4); ax[1, j].set_title(f"Pearson residual, deviance/px {dev:.3f}", fontsize=9); ax[1, j].axis("off")
    f3 = save(fig, "ctf000_3_candidates_residuals.png")
    txt.append(dict(ctf=dict(blind=dict((k, round(float(b[k]), 3)) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg", "sigma_df", "sigma_A", "sigma_ang", "margin")),
                             final=dict((k, (round(float(r[k]), 3) if isinstance(r[k], (int, float, np.floating)) else r[k])) for k in
                                        ("defocus_nm", "astigmatism_nm", "astigmatism_deg", "sigma_df", "sigma_A", "sigma_ang", "selected", "reason", "compat_z", "chi2_red") if k in r),
                             shift_A=(round(tx, 2), round(ty, 2)), candidates=devs, method=froz["method"], figs=[f1, f2, f3])))
    return txt[-1]["ctf"]


# ============================================================== diffraction: diff-001
def diff_part():
    cal = json.load(open(DCAL)) if DCAL.exists() else {}
    opts = json.load(open(DFRZ))["opts"] if DFRZ.exists() else {}
    c = CASES["diff-001"]
    P = load("diff-001")
    kpp = float(c["k_per_px_invA"])
    L = float(c["camera_length_mm"])
    kpp_formula = 44.0 / (L * LAM) / 256
    r = diff3.analyze(P, kpp, opts, cal)
    r2 = D.analyze(P, kpp)
    cen = np.array([r["center_row"], r["center_col"]])
    sp = D.spots_v1(P, cen, nmax=diff3.DEFAULTS["nmax"])
    con = diff3.ring_contrast(P, cen, sp)
    p = dict(diff3.DEFAULTS, **opts)
    keep = con >= p["c0"]
    gs, _ = D.friedel(sp, cen, kpp)
    # indexing of kept spots against gold at the fitted a
    a = r["a_raw"]
    rows = []
    for (y, x, *_), cc, kp in zip(sp, con, keep):
        R = float(np.hypot(y - cen[0], x - cen[1]))
        g = R * kpp
        N = (g * a) ** 2
        Ni = min(D.NS_ALL["au"], key=lambda n: abs(n - N))
        rows.append(dict(R_px=round(R, 2), g=round(g, 5), d_A=round(1 / g, 4), N_meas=round(N, 3), N_au=int(Ni),
                         rel_err=round(abs(np.sqrt(N / Ni) - 1), 4), contrast=round(float(cc), 1), used=bool(kp)))
    rows.sort(key=lambda d: d["R_px"])
    # the 220 worked example: spots indexed as N = 8
    s220 = [d for d in rows if d["N_au"] == 8 and d["rel_err"] < 0.01 and d["used"]]
    R220 = float(np.mean([d["R_px"] for d in s220])) if s220 else float("nan")
    g220 = R220 * kpp; d220 = 1 / g220; a220 = d220 * np.sqrt(8)
    # figure: pattern, spots, competing rings
    Lg = np.log1p(P / max(P.mean(), 1e-9))
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.9))
    ax[0].imshow(Lg, cmap="magma"); ax[0].plot(cen[1], cen[0], "c+", ms=12); ax[0].set_title(f"diff-001 (L = {L:.0f} mm, dose {c['counts_per_px']}):\nlog intensity, centre +"); ax[0].axis("off")
    ax[1].imshow(Lg, cmap="gray")
    for (y, x, *_), kp in zip(sp, keep):
        ax[1].add_patch(plt.Circle((x, y), 3.5, fill=False, color="lime" if kp else "red", lw=0.8))
    ax[1].set_title(f"{len(sp)} peak candidates: green = ring contrast ≥ {p['c0']:.0f}x\n(used), red = speckle-level (ignored)"); ax[1].axis("off")
    t = np.linspace(0, 2 * np.pi, 361)
    for j, (spn, col) in enumerate((("au", "cyan"), ("sto", "orange"))):
        axx = ax[2 + j]
        axx.imshow(Lg, cmap="gray")
        am = r[f"amap_{spn}"]
        for N in D.NS_ALL[spn][:8]:
            rr = np.sqrt(N) / am / kpp
            axx.plot(cen[1] + rr * np.cos(t), cen[0] + rr * np.sin(t), color=col, lw=0.6)
        for (y, x, *_), kp in zip(sp, keep):
            if kp:
                axx.plot(x, y, "o", mfc="none", mec="lime", ms=5)
        axx.set_xlim(0, P.shape[1]); axx.set_ylim(P.shape[0], 0); axx.axis("off")
        axx.set_title(f"{spn.upper()} rings at its best a = {am:.3f} Å\nlog evidence {r[f'logev_{spn}']:.1f}")
    f4 = save(fig, "diff001_1_spots_rings.png")
    unmatched = [d for d in rows if d["used"] and d["rel_err"] > 0.01]
    txt.append(dict(diff=dict(kpp=kpp, kpp_formula=round(kpp_formula, 8), L=L, center=[round(float(x), 2) for x in cen], n_peaks=len(sp),
                              n_used=int(keep.sum()), n_pairs=r["n_pairs"], R220=round(R220, 2), g220=round(g220, 5), d220=round(d220, 4),
                              a220=round(a220, 4), n220=len(s220), v3=dict((k, (round(v, 5) if isinstance(v, float) else v)) for k, v in r.items()),
                              v2=dict(specimen=r2["specimen"], a_A=round(r2["a_A"], 4), prob=round(r2["prob"], 4)), rows=rows,
                              unmatched=unmatched, figs=[f4])))
    return txt[-1]["diff"]


def diagnostics():
    cal = json.load(open(DCAL)) if DCAL.exists() else {}
    opts = json.load(open(DFRZ))["opts"] if DFRZ.exists() else {}
    ids = ["diff-009", "diff-015", "diff-016", "diff-025", "diff-030"]
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    out = []
    for a_, cid in zip(ax, ids):
        c = CASES[cid]
        P = load(cid); kpp = float(c["k_per_px_invA"])
        r = diff3.analyze(P, kpp, opts, cal); r2 = D.analyze(P, kpp)
        a_.imshow(np.log1p(P / max(P.mean(), 1e-9)), cmap="magma"); a_.axis("off")
        a_.set_title(f"{cid}: L {c['camera_length_mm']} mm, dose {c['counts_per_px']}\nV3 {r['specimen']} p={r['prob']:.2f} ({r['quality']}) | V2 {r2['specimen']}", fontsize=9)
        out.append(dict(case=cid, L=c["camera_length_mm"], dose=c["counts_per_px"], v3=r["specimen"], v3_p=round(r["prob"], 3), v3_a=round(r["a_A"], 4),
                        v3_quality=r["quality"], v3_crystal_lr=round(r["crystal_lr"], 1), v3_used_spots=r["n_obs"], v2=r2["specimen"], v2_p=round(r2["prob"], 3),
                        v2_a=round(r2["a_A"], 4), flag=r["flag"]))
    f = save(fig, "diag_patterns.png")
    return dict(rows=out, fig=f)


def au_sto_error():
    """A V2-archive TEST pattern of gold that V2 called STO, re-rendered, with V2's and V3's answers."""
    from temctf import diffbench3 as B
    e2 = config.RESULTS / "v3/diff/bench/eval_v2__v2archive_test.csv"
    e3 = config.RESULTS / "v3/diff/bench/eval_v3__v2archive_test.csv"
    if not (e2.exists() and e3.exists()):
        return None
    R2 = {r["case"]: r for r in csv.DictReader(open(e2, encoding="utf-8"))}
    R3 = {r["case"]: r for r in csv.DictReader(open(e3, encoding="utf-8"))}
    err = [c for c, r in R2.items() if r["specimen"] == "au" and r["pred_specimen"] == "sto"]
    if not err:
        return None
    # one fixed by V3 and one that V3 also gets wrong (if any): deterministic choice = first by case id
    fixed = sorted(c for c in err if R3[c]["pred_specimen"] == "au")
    still = sorted(c for c in err if R3[c]["pred_specimen"] != "au")
    picks = ([fixed[0]] if fixed else []) + ([still[0]] if still else [])
    rows = {r["case"]: r for r in B.rows("v2archive", "test")}
    fig, ax = plt.subplots(1, len(picks), figsize=(6 * len(picks), 5.2), squeeze=False)
    out = []
    for a_, cid in zip(ax[0], picks):
        P, kpp = B.render(rows[cid])
        r3 = diff3.analyze(P, kpp, json.load(open(DFRZ))["opts"], json.load(open(DCAL)))
        cen = (r3["center_row"], r3["center_col"])
        a_.imshow(np.log1p(P / max(P.mean(), 1e-9)), cmap="gray")
        t = np.linspace(0, 2 * np.pi, 361)
        for spn, col, aa in (("au", "cyan", float(rows[cid]["a_A"])), ("sto", "orange", r3["amap_sto"])):
            for N in D.NS_ALL[spn][:5]:
                rr = np.sqrt(N) / aa / kpp
                a_.plot(cen[1] + rr * np.cos(t), cen[0] + rr * np.sin(t), color=col, lw=0.6)
        a_.set_xlim(0, P.shape[1]); a_.set_ylim(P.shape[0], 0); a_.axis("off")
        a_.set_title(f"{cid}: TRUE gold a = {float(rows[cid]['a_A']):.3f} Å, L {rows[cid]['L_mm']} mm, dose {rows[cid]['dose']}\n"
                     f"V2 → STO (p {float(R2[cid]['pred_prob']):.2f}); V3 → {r3['specimen'].upper()} (p {r3['prob']:.2f}, {r3['quality']})\n"
                     f"cyan = gold rings (true a), orange = STO rings", fontsize=9)
        out.append(dict(case=cid, field=rows[cid]["field"], L=rows[cid]["L_mm"], dose=rows[cid]["dose"], a_true=rows[cid]["a_A"],
                        v2=R2[cid]["pred_specimen"], v2_p=R2[cid]["pred_prob"], v3=r3["specimen"], v3_p=round(r3["prob"], 3),
                        v3_quality=r3["quality"], v3_crystal_lr=round(r3["crystal_lr"], 1), logev={k: round(r3[f"logev_{k}"], 2) for k in ("au", "si", "sto", "none")}))
    f = save(fig, "au_sto_error.png")
    return dict(n_v2_errors=len(err), n_fixed_by_v3=len(fixed), rows=out, fig=f)


if __name__ == "__main__":
    res = dict(ctf=ctf_part(), diff=diff_part(), diagnostics=diagnostics(), au_sto=au_sto_error())
    if not np.isfinite(res["ctf"]["blind"]["margin"]):
        res["ctf"]["blind"]["margin"] = None  # no finite runner-up margin
    pv.write_json(OUT / "walkthrough_numbers.json", res)
    print(json.dumps({k: (v if k != "diff" else {kk: vv for kk, vv in v.items() if kk not in ("rows", "v3")}) for k, v in res.items()}, indent=1, default=str)[:6000])
