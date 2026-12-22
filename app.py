"""AKUA: water quality from Sentinel-2, calibrated on global data. Run: streamlit run app.py"""
import tempfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from akua_global import lagoon
from akua_global.acolite import read_points
from akua_global.estimate import CHOICE, LABEL, UNITS, cross_checked_correction, estimate, train
from akua_global.model import NAMES, local_offset, scores

MIN_LOCAL, MIN_DATES = 20, 5
st.set_page_config(page_title="AKUA", layout="wide")
fit = st.cache_resource(train, show_spinner="Fitting the global model")


def tendency(bias):
    k = 1 + abs(bias) / 100
    return "balanced" if k < 1.1 else f"{k:.1f}× too {'high' if bias > 0 else 'low'}"


def scatter(d, unit, color="#0c5a66"):
    d = d[(d.measured > 0) & (d.predicted > 0)]
    dom = [float(d.min(numeric_only=True).min()), float(d.max(numeric_only=True).max())]
    ax = lambda c, t: alt.X(c, title=t, scale=alt.Scale(type="log", domain=dom)) if c == "measured" else alt.Y(
        c, title=t, scale=alt.Scale(type="log", domain=dom))
    dots = alt.Chart(d).mark_circle(color=color, opacity=.45, size=40).encode(
        ax("measured", f"Measured, {unit}"), ax("predicted", f"Estimated, {unit}"),
        tooltip=[alt.Tooltip("measured", format=".3g"), alt.Tooltip("predicted", format=".3g")])
    line = alt.Chart(pd.DataFrame({"measured": dom, "predicted": dom})).mark_line(color="#888").encode(x="measured", y="predicted")
    return (line + dots).properties(height=380)


st.title("AKUA")
st.write("Estimates suspended solids, turbidity and chlorophyll-a from Sentinel-2 reflectance. "
         "The models are trained on field measurements from around the world, so they work without local samples.")
target = st.sidebar.radio("Variable", list(CHOICE), format_func=LABEL.get)
f, unit = fit(target), UNITS[target]
run, evidence = st.tabs(["Estimate", "How well it works"])

with run:
    source = st.radio("Input", ["Example: Pajarales lagoon", "Table of reflectance", "ACOLITE file and sample points"], horizontal=True)
    d = None
    if source.startswith("Example"):
        d = lagoon.load("Pajarales, Sentinel-2")[0]
        if target != "tss":
            d = d.drop(columns="tss")
        d = d.rename(columns={"tss": "measured"})
        st.caption("101 pairs of Sentinel-2 pixels and field samples, 2017–2026.")
    elif source.startswith("Table"):
        st.write("CSV with columns `blue`, `green`, `red`, `nir` (492, 560, 665 and 704 nm). Optional: `lat`, `lon`, `date`, `measured`.")
        kind = st.radio("Reflectance type", ["Rrs (1/sr)", "Water-leaving reflectance (rhow)"], horizontal=True)
        if up := st.file_uploader("Reflectance table", type="csv"):
            d = pd.read_csv(up, sep=None, engine="python")
            if missing := set(NAMES) - set(d):
                st.error("Missing columns: " + ", ".join(sorted(missing)))
                st.stop()
            d[NAMES] = d[NAMES].apply(pd.to_numeric, errors="coerce") / (np.pi if "rhow" in kind else 1)
    else:
        nc = st.file_uploader("ACOLITE L2R or L2W file", type="nc")
        pts = st.file_uploader("Sample points: CSV with `lat`, `lon` and optional `measured`, `date`", type="csv")
        if nc and pts:
            d = pd.read_csv(pts, sep=None, engine="python")
            if missing := {"lat", "lon"} - set(d):
                st.error("Missing columns: " + ", ".join(sorted(missing)))
                st.stop()
            with tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
                tmp.write(nc.getbuffer()); tmp.flush()
                try:
                    bands, kind = read_points(tmp.name, d)
                except ValueError as e:
                    st.error(str(e)); st.stop()
            d = d.drop(columns=NAMES, errors="ignore").join(bands)
            if kind == "rhos":
                st.warning("This file holds surface reflectance (rhos), not water-leaving reflectance. Expect larger errors.")

    if d is not None:
        factor, e = 1.0, estimate(f, d)
        if "measured" in d:
            d["measured"] = pd.to_numeric(d["measured"], errors="coerce")
            ok = (d["measured"] > 0) & (e["estimate"] > 0)
            if ok.any():
                y, p = d.loc[ok, "measured"], e.loc[ok, "estimate"]
                s = scores(y, p)
                a, b, c = st.columns(3)
                a.metric("Typical error, global model", f"{s['median_error_pct']:.0f}%")
                b.metric("Samples inside the range", f"{((y >= e.loc[ok, 'low']) & (y <= e.loc[ok, 'high'])).mean():.0%}")
                dates = d.loc[ok, "date"].astype(str) if "date" in d else pd.Series(dtype=str)
                if ok.sum() >= MIN_LOCAL and dates.nunique() >= MIN_DATES:
                    t = scores(y, cross_checked_correction(y, p, dates))["median_error_pct"]
                    c.metric("With local correction", f"{t:.0f}%", help="Scored on sampling dates not used for the correction.")
                    if st.checkbox("Apply the local correction", value=bool(t < s["median_error_pct"] - 5)):
                        factor = local_offset(p, y)
                        e = estimate(f, d, factor)
                else:
                    c.caption(f"A local correction needs at least {MIN_LOCAL} samples from {MIN_DATES} dates.")
                st.altair_chart(scatter(pd.DataFrame({"measured": y, "predicted": e.loc[ok, "estimate"]}), unit))
        out = d.join(e)
        if n := int(e["outside_training_range"].sum()):
            st.warning(f"{n} of {len(e)} rows are brighter or darker than almost all the training data, or have no red value. Treat them with care.")
        if {"lat", "lon"} <= set(out):
            st.map(out.dropna(subset=["lat", "lon", "estimate"]), latitude="lat", longitude="lon")
        st.dataframe(out, hide_index=True)
        st.caption(f"Estimates in {unit}. About two in three true values should fall between low and high.")
        st.download_button("Download results", out.to_csv(index=False), f"akua_{target}.csv", "text/csv")

with evidence:
    s = f["scores"]
    st.subheader(f"{LABEL[target]}: tested on data providers the model never saw")
    a, b, c = st.columns(3)
    a.metric("Typical error", f"{s['median_error_pct']:.0f}%")
    b.metric("Samples", f"{s['n']:,}")
    c.metric("Data providers", f["providers"])
    st.altair_chart(scatter(f["test"], unit))
    if target == "tss":
        st.subheader("Tested on two Colombian lagoons, with no local data")
        rows = []
        for name, (_, sensor, _) in lagoon.SETS.items():
            L, g = lagoon.load(name)[0], fit("tss", sensor)
            r = scores(L.tss, estimate(g, L)["estimate"])
            rows.append({"Lagoon and satellite": name, "Samples": len(L), "Typical error": f"{r['median_error_pct']:.0f}%", "Tendency": tendency(r["bias_pct"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.write("Sentinel-2 transfers well enough to match a locally trained model. Landsat 8 underestimates strongly, so this app does not offer it.")
    else:
        st.info("This variable has not been tested on the lagoons, because no local measurements are available here.")
    st.caption("Training data: GLORIA, Lehmann et al. (2023), CC BY 4.0. Typical error is the median ratio between estimate and measurement.")
