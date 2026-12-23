"""Streamlit dashboard. Run: streamlit run app.py"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import METRICS_PATH, PROCESSED_CSV

st.set_page_config(page_title="Pakistan Heavy-Rain Risk", layout="wide")
st.title("Pakistan Heavy-Rain & Flood-Risk Data Platform")
st.caption(
    "Portfolio prototype. Heavy rain is a proxy for one flood driver — "
    "this is not an official flood forecast."
)

if not PROCESSED_CSV.exists():
    st.warning(
        "No data yet. Run `python -m src.ingest --start 2015-01-01 "
        "--end 2024-12-31`, then `python -m src.train`, and refresh."
    )
    st.stop()

df = pd.read_csv(PROCESSED_CSV, parse_dates=["date"])
location = st.sidebar.selectbox("Location", sorted(df["location"].unique()))
local = df[df["location"] == location].sort_values("date").copy()
local["precip_roll_7d"] = local["precipitation_sum"].rolling(7).sum()
local["precip_roll_30d"] = local["precipitation_sum"].rolling(30).sum()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Days of data", f"{len(local):,}")
col2.metric("Heavy-rain days (≥25 mm)", int((local["precipitation_sum"] >= 25).sum()))
col3.metric("Wettest day (mm)", f"{local['precipitation_sum'].max():.1f}")
col4.metric("Mean daily rain (mm)", f"{local['precipitation_sum'].mean():.2f}")

st.subheader(f"Daily and rolling precipitation — {location}")
st.line_chart(
    local.set_index("date")[["precipitation_sum", "precip_roll_7d"]]
)

if "soil_moisture_0_to_7cm_mean" in local.columns:
    st.subheader("Surface soil moisture (0–7 cm, m³/m³)")
    st.caption(
        "Saturated soil turns heavy rain into runoff. This v1.1 feature "
        "lifted test PR-AUC from 0.1365 to 0.1941."
    )
    st.line_chart(local.set_index("date")[["soil_moisture_0_to_7cm_mean"]])

st.subheader("Wettest days")
st.dataframe(
    local.nlargest(10, "precipitation_sum")[
        ["date", "precipitation_sum", "rain_sum", "precipitation_hours"]
    ],
    use_container_width=True,
)

if METRICS_PATH.exists():
    st.subheader("Model evaluation (temporal split)")
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    st.write(f"**Selected model:** `{report['selected_model']}`")
    rows = []
    for name, result in report["results"].items():
        row = {"model": name}
        for split in ("validation", "test"):
            if split in result:
                row[f"{split}_pr_auc"] = round(result[split]["pr_auc"], 4)
                row[f"{split}_recall"] = round(
                    result[split]["recall_at_threshold"], 3
                )
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.info(" ".join(report["limitations"]))
else:
    st.info("Train the model with `python -m src.train` to see evaluation here.")
