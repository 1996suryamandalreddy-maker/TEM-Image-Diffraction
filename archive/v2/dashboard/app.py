"""TEM analysis V2 dashboard (Streamlit + Plotly).  Launch:  run_dashboard.ps1   (or: streamlit run dashboard/app.py)

Tabs: 1 Dataset explorer | 2 Blind CTF | 3 Digital twin | 4 Diffraction | 5 Benchmarking | 6 Learn the CTF
Every analysis runs on demand (button) and can be exported (CSV / JSON / PNG).
"""
import csv
import io as _io
import json
import sys
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temctf import config, physics  # noqa: E402
from temctf.physics import polar_to_cart  # noqa: E402

st.set_page_config(page_title="TEM analysis V2", layout="wide")


# ------------------------------------------------------------------ cached helpers
@st.cache_data
def cases():
    return list(csv.DictReader(open(config.CASES_CSV)))


@st.cache_data
def load_case(fname):
    z = np.load(config.DATA / fname)
    return z[z.files[0]].astype(float)


@st.cache_data
def predictions():
    out = {}
    for p in sorted((ROOT / "submissions").glob("predictions_*.csv")):
        out[p.stem.replace("predictions_", "")] = {r["case"]: r for r in csv.DictReader(open(p))}
    return out


@st.cache_resource
def blind_fitter():
    from temctf.methods import V2Blind
    return V2Blind()


@st.cache_resource
def twin_field(fid):
    from temctf import datasets
    return datasets.field(fid)


def log_ps(img):
    F = np.fft.fftshift(np.abs(np.fft.fft2(img - img.mean())) ** 2)
    return np.log1p(F / np.median(F))


def png_bytes(arr, cmap="gray", title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(arr, cmap=cmap); ax.set_title(title); ax.axis("off")
    b = _io.BytesIO(); fig.savefig(b, format="png", dpi=120, bbox_inches="tight"); plt.close(fig)
    return b.getvalue()


def heat(arr, title, cmap="gray", height=420):
    fig = px.imshow(arr, color_continuous_scale=cmap, title=title, aspect="equal")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=30, b=0), coloraxis_showscale=False)
    fig.update_xaxes(showticklabels=False); fig.update_yaxes(showticklabels=False)
    return fig


def jsonable(d):
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()
            if not isinstance(v, (list, dict, tuple, np.ndarray))}


# ------------------------------------------------------------------ sidebar: data source
st.sidebar.title("TEM analysis · V2")
src = st.sidebar.radio("Data source", ["Challenge case", "Upload a file"])
C = cases()
img, meta = None, {}
if src == "Challenge case":
    part = st.sidebar.selectbox("Part", ["ctf", "diffraction"])
    sel = st.sidebar.selectbox("Case", [c["case"] for c in C if c["part"] == part])
    meta = next(c for c in C if c["case"] == sel)
    img = load_case(meta["file"])
else:
    up = st.sidebar.file_uploader("Image or pattern (npz, npy, tif, mrc, h5, dm3/dm4, emd)")
    part = st.sidebar.selectbox("Kind", ["ctf", "diffraction"])
    if up is not None:
        from temctf import io as tio
        tmp = ROOT / "data" / ("upload_" + up.name)
        tmp.write_bytes(up.getvalue())
        img, m = tio.load(tmp)
        meta = {"case": up.name, "part": part, "counts_per_px": "counts" if tio.counts_like(img) else "noise-free",
                "pixel_A": m["pixel_A"] or config.PIXEL_A, "k_per_px_invA": m["k_per_px_invA"] or ""}
    meta["pixel_A"] = st.sidebar.number_input("Pixel size (Å)", value=float(meta.get("pixel_A") or config.PIXEL_A), format="%.6f")
    if part == "diffraction":
        meta["k_per_px_invA"] = st.sidebar.number_input("k per pixel (1/Å)", value=float(meta.get("k_per_px_invA") or 0.00457), format="%.8f")
st.sidebar.caption("Truth for the challenge is held by the organisers: every number shown for challenge cases is an "
                   "estimate. Accuracy figures come from independent simulated validation sets (Benchmarking tab).")

tabs = st.tabs(["1 · Dataset explorer", "2 · Blind CTF", "3 · Digital twin", "4 · Diffraction", "5 · Benchmarking", "6 · Learn the CTF"])

# ------------------------------------------------------------------ 1 dataset explorer
with tabs[0]:
    st.subheader("Dataset explorer")
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe([{k: c[k] for k in ("case", "part", "counts_per_px", "camera_length_mm")} for c in C], height=420)
    with c2:
        if img is not None:
            a, b = st.columns(2)
            a.plotly_chart(heat(img if part == "ctf" else np.log1p(np.clip(img, 0, None) / max(img.mean(), 1e-9)),
                                f"{meta.get('case', '')} ({'image' if part == 'ctf' else 'log pattern'})"), use_container_width=True)
            if part == "ctf":
                b.plotly_chart(heat(log_ps(img), "log power spectrum", "viridis"), use_container_width=True)
            st.json({k: meta[k] for k in meta if k in ("case", "part", "kV", "Cs_mm", "pixel_A", "counts_per_px", "camera_length_mm", "k_per_px_invA")})
            P = predictions()
            if P and meta.get("case") in next(iter(P.values()), {}):
                st.markdown("**Submitted estimates for this case, by method** (not accuracy: no truth)")
                st.dataframe([{"method": m, **{k: v for k, v in d[meta["case"]].items() if k != "case" and v != ""}} for m, d in P.items()])

# ------------------------------------------------------------------ 2 blind CTF
with tabs[1]:
    st.subheader("Blind CTF fit (specimen-independent)")
    if img is None or part != "ctf":
        st.info("Select a CTF case or upload an image.")
    else:
        if st.button("Run blind fit", key="btn_blind"):
            with st.spinner("Welch spectrum, global grid, least-squares refinement ..."):
                r = blind_fitter()(img, {"field": None})
                st.session_state["blind"] = (meta.get("case"), r)
        if st.session_state.get("blind", (None,))[0] == meta.get("case"):
            r = st.session_state["blind"][1]
            from temctf.pipeline import confidence
            cls, flags = confidence(r)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("defocus (nm)", f"{r['defocus_nm']:.2f}", f"± {r['sigma_df']:.2f}", delta_color="off")
            m2.metric("astigmatism A1 (nm)", f"{r['astigmatism_nm']:.2f}", f"± {r['sigma_A']:.2f}", delta_color="off")
            m3.metric("axis (deg, mod 180)", f"{r['astigmatism_deg']:.1f}", f"± {r['sigma_ang']:.1f}", delta_color="off")
            m4.metric("confidence", cls, f"{r['sec']:.1f} s", delta_color="off")
            for f in flags:
                st.warning(f)
            Pm, Mm = blind_fitter().B.model_spectrum_2d(img, r["raw_defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"])
            half = np.where(np.isfinite(Pm), Pm, np.nan)
            comb = np.where(np.indices(Pm.shape)[1] < Pm.shape[1] // 2, np.log(half), np.log(np.where(np.isfinite(Mm), Mm, np.nan)))
            st.plotly_chart(heat(comb, "measured Welch spectrum (left) | fitted model (right), fit annulus", "viridis", 480), use_container_width=True)
            d = jsonable(r)
            st.download_button("Download JSON", json.dumps(d, indent=1, default=float), f"{meta.get('case')}_blind.json")
            st.download_button("Download CSV", "\n".join([",".join(d), ",".join(str(v) for v in d.values())]), f"{meta.get('case')}_blind.csv")
            st.download_button("Download PNG (spectrum)", png_bytes(comb, "viridis", "data | model"), f"{meta.get('case')}_blind.png")

# ------------------------------------------------------------------ 3 digital twin
with tabs[2]:
    st.subheader("Digital twin (known specimen): simulate, compare, refine")
    if img is None or part != "ctf":
        st.info("Select a CTF case.")
    else:
        from temctf import datasets
        fields = ["ch_0_0"] + datasets.tem_fields("nb_") + datasets.tem_fields("xyzg_test_")[:3] + datasets.tem_fields("au_test_")[:2]
        fid = st.selectbox("Specimen field (ch_0_0 = TEM-view stage 0,0, the challenge field)", fields)
        b0 = st.session_state.get("blind", (None, {}))[1] if st.session_state.get("blind", (None,))[0] == meta.get("case") else {}
        c1, c2, c3 = st.columns(3)
        df = c1.slider("defocus (nm)", -200.0, 30.0, float(b0.get("defocus_nm", -80.0)), 0.1)
        A = c2.slider("A1 (nm)", 0.0, 50.0, float(b0.get("astigmatism_nm", 10.0)), 0.1)
        ang = c3.slider("axis (deg)", 0.0, 180.0, float(b0.get("astigmatism_deg", 45.0)), 0.5)
        F = twin_field(fid)
        sim = F.image_polar(df, A, ang)
        s = img.mean() / sim.mean()
        res = (img - s * sim) / np.sqrt(np.maximum(s * sim, 1e-9)) if meta.get("counts_per_px") != "noise-free" else img - s * sim
        a, b, c = st.columns(3)
        a.plotly_chart(heat(img, "data"), use_container_width=True)
        b.plotly_chart(heat(sim, "twin image at these settings"), use_container_width=True)
        c.plotly_chart(heat(res, "residual (Pearson)", "RdBu"), use_container_width=True)
        st.caption(f"reduced chi^2 at these settings: {np.mean(res ** 2):.4f} (1 = Poisson-consistent)")
        if st.button("Run hybrid: blind → compatibility → twin refinement", key="btn_hyb"):
            from temctf.methods import HybridMethod
            with st.spinner("blind fit, compatibility test, Fisher scoring ..."):
                h = HybridMethod()(img, {"field": fid, "dose": meta.get("counts_per_px", "200")})
            st.session_state["hyb"] = h
        if "hyb" in st.session_state:
            h = st.session_state["hyb"]
            st.success(f"selected: {h['selected']} — {h['reason']}")
            st.dataframe([jsonable(h)])
            st.download_button("Download JSON", json.dumps(jsonable(h), indent=1, default=float), "hybrid.json")

# ------------------------------------------------------------------ 4 diffraction
with tabs[3]:
    st.subheader("Blind diffraction: specimen and lattice parameter")
    if img is None or part != "diffraction":
        st.info("Select a diffraction case or upload a pattern.")
    else:
        kpp = float(meta.get("k_per_px_invA") or 0)
        if st.button("Analyse pattern", key="btn_diff"):
            from temctf import diffraction
            with st.spinner("centre, spots, Friedel pairs, indexing ..."):
                st.session_state["diff"] = (meta.get("case"), diffraction.analyze(img, kpp))
        if st.session_state.get("diff", (None,))[0] == meta.get("case"):
            r = st.session_state["diff"][1]
            m1, m2, m3 = st.columns(3)
            m1.metric("specimen", r["specimen"], f"p = {r['prob']:.3f}", delta_color="off")
            m2.metric("a (Å)", f"{r['a_A']:.4f}", f"± {r['sigma_a']:.4f}", delta_color="off")
            m3.metric("indexed spots", r["n_indexed"])
            if r["flag"]:
                st.warning(r["flag"])
            rep = ROOT / "submissions" / "report_hybrid.csv"
            if meta.get("case") and rep.exists():
                import csv as _csv
                b = next((x for x in _csv.DictReader(open(rep)) if x["case"] == meta.get("case") and x.get("a_blind")), None)
                if b:
                    st.info(f"Challenge-batch prior (all 32 patterns pooled, temctf/diffprior.py): a = {float(b['a_A']):.4f} Å "
                            f"(posterior sd {float(b['a_post_sd']):.4f}; P(room temperature) = {float(b['p_room']):.2f}). "
                            "This is the value submitted in predictions.csv.")
            L = np.log1p(np.clip(img, 0, None) / max(img.mean(), 1e-9))
            fig = heat(L, "pattern with the identified specimen's rings", "magma", 560)
            from temctf.diffraction import NS_ALL
            t = np.linspace(0, 2 * np.pi, 361)
            for N in NS_ALL[r["specimen"]][:10]:
                rr = np.sqrt(N) / r["a_A"] / kpp
                fig.add_trace(go.Scatter(x=r["center_col"] + rr * np.cos(t), y=r["center_row"] + rr * np.sin(t), mode="lines",
                                         line=dict(width=0.7, color="cyan"), name=f"N={int(N)}", showlegend=False))
            fig.update_xaxes(range=[-0.5, img.shape[1] - 0.5], autorange=False)
            fig.update_yaxes(range=[img.shape[0] - 0.5, -0.5], autorange=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe([{"candidate": s, "p": r[f"p_{s}"], "explained": r[f"expl_{s}"], "a at best": r[f"aev_{s}"], "veto": r[f"veto_{s}"]} for s in ("au", "si", "sto")])
            st.download_button("Download JSON", json.dumps(jsonable(r), indent=1, default=float), f"{meta.get('case')}_diff.json")

# ------------------------------------------------------------------ 5 benchmarking
with tabs[4]:
    st.subheader("Benchmarks on independent simulated validation data")
    st.caption("Truth = known simulation parameters on specimen fields never used for fitting or calibration. "
               "Challenge-case comparisons between methods are agreement, not accuracy.")
    bdir = ROOT / "results" / "bench"
    files = sorted(p.name for p in bdir.glob("*.csv")) if bdir.exists() else []
    pick = st.multiselect("Benchmark result files", files, default=[f for f in files if f.endswith("__test.csv")][:4])
    rows = []
    for f in pick:
        for r in csv.DictReader(open(bdir / f)):
            r["run"] = f.replace(".csv", "")
            rows.append(r)
    if rows and "score" in rows[0]:
        import pandas as pd
        df_ = pd.DataFrame(rows)
        df_["score"] = df_["score"].astype(float)
        grp = "dose" if "dose" in df_ else "group"
        st.plotly_chart(px.box(df_, x=grp, y="score", color="run", points=False, title="case scores by group"), use_container_width=True)
        if "defocus_nm" in df_ and "true_df" in df_:
            df_["defocus error (nm)"] = df_["defocus_nm"].astype(float) - df_["true_df"].astype(float)
            st.plotly_chart(px.histogram(df_, x="defocus error (nm)", color="run", barmode="overlay", nbins=80), use_container_width=True)
        st.dataframe(df_.groupby("run")["score"].describe())
        st.download_button("Download combined CSV", df_.to_csv(index=False), "benchmark.csv")
    for j in ("blind_ablation_val.json", "bias_physics/bias_physics.json", "calibration/blind_calibration.json", "stage_verify.json"):
        p = ROOT / "results" / j
        if p.exists():
            with st.expander(j):
                st.json(json.loads(p.read_text()) if p.stat().st_size < 400_000 else {"note": "large file; open it directly"})

# ------------------------------------------------------------------ 6 educational
with tabs[5]:
    st.subheader("Learn the CTF: what defocus, astigmatism and Cs do to an image")
    st.markdown(
        "The objective lens adds a phase **χ(k) = π λ k² Δf + ½ π Cs λ³ k⁴** (plus a two-fold term for astigmatism) to "
        "every spatial frequency k. For a thin (weak-phase) specimen the image contrast at frequency k is multiplied by "
        "**sin χ(k)**: the CTF. Its zeros are the dark *Thon rings* of the power spectrum; fitting their positions gives "
        "the defocus. Astigmatism makes the rings elliptical: the long axis tells the direction, the ellipticity the size.")
    c1, c2, c3, c4 = st.columns(4)
    kV = c1.select_slider("kV", [80, 120, 200, 300], 200)
    Cs = c2.slider("Cs (mm)", 0.0, 3.0, 1.2, 0.1)
    dfe = c3.slider("defocus (nm)", -300.0, 100.0, -80.0, 1.0)
    Ae = c4.slider("A1 (nm)", 0.0, 60.0, 10.0, 0.5)
    ange = st.slider("astigmatism axis (deg)", 0.0, 180.0, 30.0, 1.0)
    lam = physics.wavelength_A(kV)
    n = 256; kmax = 0.6
    k1 = np.linspace(-kmax, kmax, n)
    KX, KY = np.meshgrid(k1, k1)
    Ax, Ay = polar_to_cart(Ae, ange)
    chi = physics.chi_cart(KX**2 + KY**2, np.arctan2(KY, KX), lam, dfe, Ax, Ay, Cs * 1e7)
    Et = physics.envelope_temporal(KX**2 + KY**2, lam, physics.focal_spread_A(kV))
    a, b = st.columns(2)
    a.plotly_chart(heat((np.sin(chi) * Et) ** 2, "CTF² (Thon rings) with temporal envelope", "gray"), use_container_width=True)
    kk = np.linspace(0, kmax, 600)
    c1d = physics.chi_cart(kk**2, 0 * kk, lam, dfe, 0, 0, Cs * 1e7)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=kk, y=np.sin(c1d) * physics.envelope_temporal(kk**2, lam, physics.focal_spread_A(kV)), name="sin χ · E_t"))
    fig.add_trace(go.Scatter(x=kk, y=physics.envelope_temporal(kk**2, lam, physics.focal_spread_A(kV)), name="E_t envelope", line=dict(dash="dot")))
    fig.update_layout(xaxis_title="k (1/Å)", yaxis_title="CTF", height=420, title="radial CTF (isotropic part)")
    b.plotly_chart(fig, use_container_width=True)
    st.caption(f"λ = {lam:.5f} Å · Scherzer defocus = {physics.scherzer_defocus_nm(Cs, kV):.1f} nm · first zero at "
               f"k = {physics.first_zero_k(dfe, Cs, kV):.3f} 1/Å. Near focus the first zero moves to high k: few rings, a hard fit.")
