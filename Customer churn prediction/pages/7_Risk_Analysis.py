"""Page 7: Customer Risk Analysis — Dynamic Thresholds, Risk Segmentation & High-Risk Watchlist."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from config.config import COLOR_PALETTE
from src.prediction import dataframe_to_csv_bytes
from src.risk_classification import apply_risk_classification, summarize_risk_distribution
from src.ui_helpers import render_kpi_card, render_page_header

render_page_header(
    "Customer Risk Analysis",
    "Segment scored customers into Low, Medium, and High churn risk tiers with configurable probability thresholds.",
)

scored_df = st.session_state.get("bulk_prediction_df")
if scored_df is None or scored_df.empty:
    st.info(
        "No scored customer predictions found yet. Run **Bulk Prediction** on the **Customer Churn Prediction** page first."
    )
    st.stop()

# Threshold controls synchronized with Settings
with st.expander("Adjust Risk Probability Thresholds", expanded=False):
    t1, t2 = st.columns(2)
    with t1:
        low_max = st.slider(
            "Low Risk Upper Bound (Below %)",
            min_value=10,
            max_value=50,
            value=int(st.session_state["low_risk_max"] * 100),
            step=5,
        ) / 100.0
    with t2:
        high_min = st.slider(
            "High Risk Lower Bound (% and Above)",
            min_value=50,
            max_value=90,
            value=int(st.session_state["high_risk_min"] * 100),
            step=5,
        ) / 100.0

    if low_max >= high_min:
        st.error("Low-risk threshold must be strictly lower than High-risk threshold.")
    else:
        st.session_state["low_risk_max"] = low_max
        st.session_state["high_risk_min"] = high_min
        scored_df = apply_risk_classification(scored_df, low_risk_max=low_max, high_risk_min=high_min)
        st.session_state["bulk_prediction_df"] = scored_df

summary = summarize_risk_distribution(scored_df)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Scored", f"{summary['total']:,}", f"Mean Prob: {summary['avg_probability']*100:.1f}%", "blue")
with c2:
    render_kpi_card("High Risk", f"{summary['high_count']:,}", f">= {st.session_state['high_risk_min']*100:.0f}% prob ({summary['high_pct']}%)", "red")
with c3:
    render_kpi_card("Medium Risk", f"{summary['medium_count']:,}", f"{st.session_state['low_risk_max']*100:.0f}%–{st.session_state['high_risk_min']*100:.0f}% ({summary['medium_pct']}%)", "amber")
with c4:
    render_kpi_card("Low Risk", f"{summary['low_count']:,}", f"< {st.session_state['low_risk_max']*100:.0f}% prob ({summary['low_pct']}%)", "green")

st.write("")
ch_left, ch_right = st.columns(2)
with ch_left:
    dist_df = scored_df["risk_category"].value_counts().reset_index()
    dist_df.columns = ["Risk Category", "Customers"]
    fig_pie = px.pie(
        dist_df,
        names="Risk Category",
        values="Customers",
        hole=0.5,
        color="Risk Category",
        color_discrete_map={
            "Low Risk": COLOR_PALETTE["low_risk"],
            "Medium Risk": COLOR_PALETTE["medium_risk"],
            "High Risk": COLOR_PALETTE["high_risk"],
        },
        title="Customer Risk Tier Distribution",
    )
    fig_pie.update_layout(template="plotly_white")
    st.plotly_chart(fig_pie, width="stretch")

with ch_right:
    fig_hist = px.histogram(
        scored_df,
        x="churn_probability",
        color="risk_category",
        nbins=25,
        color_discrete_map={
            "Low Risk": COLOR_PALETTE["low_risk"],
            "Medium Risk": COLOR_PALETTE["medium_risk"],
            "High Risk": COLOR_PALETTE["high_risk"],
        },
        title="Predicted Churn Probability Distribution",
    )
    fig_hist.update_layout(template="plotly_white", xaxis_title="Predicted Churn Probability", yaxis_title="Customers")
    st.plotly_chart(fig_hist, width="stretch")

st.subheader("High-Risk & Prioritized Customer Watchlist (Sorted by Highest Probability)")
selected_tiers = st.multiselect(
    "Filter Risk Categories",
    options=["High Risk", "Medium Risk", "Low Risk"],
    default=["High Risk", "Medium Risk"],
)
filtered = (
    scored_df[scored_df["risk_category"].isin(selected_tiers)]
    .sort_values("churn_probability", ascending=False)
    .reset_index(drop=True)
)
st.dataframe(filtered, width="stretch")

st.download_button(
    "Export Filtered Risk List (CSV)",
    data=dataframe_to_csv_bytes(filtered),
    file_name="customer_risk_watchlist.csv",
    mime="text/csv",
)
