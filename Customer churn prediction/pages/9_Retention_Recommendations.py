"""Page 9: Retention Recommendations — Rule-Based Retention Engine & Action Plan."""

from __future__ import annotations

import streamlit as st

from src.prediction import dataframe_to_csv_bytes
from src.recommendation_engine import generate_bulk_recommendations
from src.ui_helpers import render_kpi_card, render_page_header

render_page_header(
    "Customer Retention Recommendations",
    "Actionable, risk-tiered retention strategies generated from business rules and model probabilities.",
)

st.info(
    "**Transparency Notice:** Recommendations are rule-based operational playbooks derived from observed account "
    "attributes and predicted churn risk. They do **not** invent customer complaint histories or satisfaction scores, "
    "and discounts are **not** guaranteed to prevent churn."
)

scored_df = st.session_state.get("bulk_prediction_df")
if scored_df is None or scored_df.empty:
    st.warning(
        "No scored customers found yet. Run **Bulk Prediction** on the **Customer Churn Prediction** page "
        "to generate customer-wise retention recommendations."
    )
    st.stop()

# Allow configuring retention rule parameters live
with st.expander("Configure Retention Playbook Rules", expanded=False):
    cfg = st.session_state["retention_config"]
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        max_disc = st.slider("Max Suggested Discount (%)", 0, 30, int(cfg.get("max_discount_pct", 15)), 5)
    with r2:
        high_clv = st.number_input("High-Spend MRR Threshold ($)", 20.0, 200.0, float(cfg.get("prioritize_high_clv_threshold", 65.0)), 5.0)
    with r3:
        allow_contract = st.checkbox("Include Contract Upgrade Offers", value=bool(cfg.get("allow_contract_incentive", True)))
    with r4:
        allow_bundle = st.checkbox("Include Service Bundle Trials", value=bool(cfg.get("allow_service_bundle_offer", True)))

    if st.button("Apply Updated Retention Rules"):
        st.session_state["retention_config"] = {
            "max_discount_pct": max_disc,
            "prioritize_high_clv_threshold": high_clv,
            "allow_contract_incentive": allow_contract,
            "allow_service_bundle_offer": allow_bundle,
        }
        base_cols = [
            c
            for c in scored_df.columns
            if c not in {
                "retention_priority",
                "retention_strategy",
                "recommended_action",
                "recommendation_reason",
                "retention_opportunity",
            }
        ]
        scored_df = generate_bulk_recommendations(
            scored_df[base_cols],
            retention_config=st.session_state["retention_config"],
        )
        st.session_state["bulk_prediction_df"] = scored_df
        st.success("Regenerated retention recommendations with updated business rules.")

prio_counts = scored_df["retention_priority"].value_counts().to_dict() if "retention_priority" in scored_df.columns else {}
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Critical Priority", f"{prio_counts.get('Critical', 0):,}", "High Risk + High MRR", "red")
with c2:
    render_kpi_card("High Priority", f"{prio_counts.get('High', 0):,}", "High Risk accounts", "amber")
with c3:
    render_kpi_card("Medium Priority", f"{prio_counts.get('Medium', 0):,}", "Proactive bundling tier", "purple")
with c4:
    render_kpi_card("Low Priority", f"{prio_counts.get('Low', 0):,}", "Loyalty / cross-sell tier", "green")

st.write("")
p_filter = st.multiselect(
    "Filter by Priority Level",
    options=["Critical", "High", "Medium", "Low"],
    default=["Critical", "High", "Medium"],
)

view_df = scored_df[scored_df["retention_priority"].isin(p_filter)] if p_filter else scored_df
display_cols = [
    c
    for c in [
        "customerID",
        "customer_code",
        "risk_category",
        "churn_probability_pct",
        "Contract",
        "MonthlyCharges",
        "tenure",
        "retention_priority",
        "retention_strategy",
        "recommended_action",
        "recommendation_reason",
        "retention_opportunity",
    ]
    if c in view_df.columns
]

st.dataframe(view_df[display_cols], width="stretch")

st.download_button(
    "Download Retention Action Plan (CSV)",
    data=dataframe_to_csv_bytes(view_df[display_cols]),
    file_name="customer_retention_action_plan.csv",
    mime="text/csv",
)
