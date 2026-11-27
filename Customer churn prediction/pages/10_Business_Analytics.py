"""Page 10: Business Analytics — Revenue, Segmentation, Risk Exposure & Power BI Exports."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config.config import COLOR_PALETTE
from src.eda import (
    compute_eda_kpis,
    plot_churn_rate_bar,
    plot_revenue_comparison,
    prepare_eda_dataframe,
)
from src.model_evaluation import build_comparison_table
from src.risk_classification import summarize_risk_distribution
from src.ui_helpers import (
    export_power_bi_datasets,
    get_active_dataset,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    "Business Analytics & Power BI Export",
    "Executive revenue metrics, customer segmentation, risk-weighted exposure, and Power BI-ready exports.",
)

df = get_active_dataset()
scored_df = st.session_state.get("bulk_prediction_df")
target_col = st.session_state.get("target_col")

if df is None and scored_df is None:
    st.warning("No dataset or prediction batch loaded yet. Upload data in **Data Management** first.")
    st.stop()

base_df = df if df is not None else scored_df

# Filters
with st.expander("Dashboard Filters", expanded=False):
    f1, f2 = st.columns(2)
    filtered = base_df.copy()
    with f1:
        if "Contract" in filtered.columns:
            opts = sorted(filtered["Contract"].dropna().astype(str).unique().tolist())
            sel = st.multiselect("Contract", opts, default=opts)
            if sel:
                filtered = filtered[filtered["Contract"].astype(str).isin(sel)]
    with f2:
        if "PaymentMethod" in filtered.columns:
            opts = sorted(filtered["PaymentMethod"].dropna().astype(str).unique().tolist())
            sel = st.multiselect("Payment Method", opts, default=opts)
            if sel:
                filtered = filtered[filtered["PaymentMethod"].astype(str).isin(sel)]

kpis = compute_eda_kpis(filtered, target_col=target_col)
risk_sum = summarize_risk_distribution(scored_df) if (scored_df is not None and not scored_df.empty) else None

st.subheader("Observed Historical KPIs")
r1c1, r1c2, r1c3, r1c4 = st.columns(4)
with r1c1:
    render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", f"Retained: {kpis['retained_customers']:,}", "blue")
with r1c2:
    render_kpi_card(
        "Retention Rate",
        f"{kpis['retention_rate_pct']:.1f}%" if kpis["has_target"] else "N/A",
        f"Churn Rate: {kpis['churn_rate_pct']:.1f}%" if kpis["has_target"] else "No target label",
        "green",
    )
with r1c3:
    render_kpi_card("Observed Monthly Revenue", f"${kpis['monthly_revenue']:,.2f}", f"Avg: ${kpis['avg_monthly_charges']:,.2f}/mo", "purple")
with r1c4:
    render_kpi_card(
        "Observed Churned MRR",
        f"${kpis['churned_monthly_revenue']:,.2f}" if kpis["has_target"] else "N/A",
        "Associated with historical churned rows",
        "red",
    )

st.write("")
st.subheader("Predicted Risk & Estimated Revenue at Risk")
if risk_sum:
    est_at_risk_mrr = 0.0
    if "MonthlyCharges" in scored_df.columns:
        est_at_risk_mrr = float(
            (pd.to_numeric(scored_df["MonthlyCharges"], errors="coerce").fillna(0) * scored_df["churn_probability"]).sum()
        )
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("High-Risk Customers", f"{risk_sum['high_count']:,}", f"{risk_sum['high_pct']}% of scored", "red")
    with p2:
        render_kpi_card("Medium-Risk Customers", f"{risk_sum['medium_count']:,}", f"{risk_sum['medium_pct']}% of scored", "amber")
    with p3:
        render_kpi_card("Low-Risk Customers", f"{risk_sum['low_count']:,}", f"{risk_sum['low_pct']}% of scored", "green")
    with p4:
        render_kpi_card("Estimated Prob-Weighted MRR at Risk", f"${est_at_risk_mrr:,.2f}", "Predicted exposure (not realized loss)", "purple")
else:
    st.info("Score customers in **Customer Churn Prediction -> Bulk Prediction** to populate predicted risk & revenue-at-risk metrics.")

st.write("")
eda_df = prepare_eda_dataframe(filtered, target_col=target_col)
g1, g2 = st.columns(2)
with g1:
    if "MonthlyCharges" in eda_df.columns:
        st.plotly_chart(plot_revenue_comparison(eda_df), width="stretch")
with g2:
    if "Contract" in eda_df.columns and kpis["has_target"]:
        st.plotly_chart(plot_churn_rate_bar(eda_df, "Contract", "Churn Rate (%) by Contract"), width="stretch")

g3, g4 = st.columns(2)
with g3:
    if "customer_value_segment" in eda_df.columns:
        seg = eda_df.groupby("customer_value_segment").size().reset_index(name="Customers")
        fig_seg = px.bar(
            seg,
            x="customer_value_segment",
            y="Customers",
            color="customer_value_segment",
            title="Customer Value Segmentation",
            color_discrete_sequence=[COLOR_PALETTE["primary"], COLOR_PALETTE["purple"], COLOR_PALETTE["indigo"], COLOR_PALETTE["retained"]],
        )
        fig_seg.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(fig_seg, width="stretch")
with g4:
    if "PaymentMethod" in eda_df.columns and kpis["has_target"]:
        st.plotly_chart(plot_churn_rate_bar(eda_df, "PaymentMethod", "Churn Rate (%) by Payment Method"), width="stretch")

st.markdown("---")
st.subheader("Power BI Export Center")
st.caption(
    "Generate clean CSV files in `exports/` ready for Power BI Desktop import. "
    "See `POWER_BI_GUIDE.md` for data modeling and visual setup instructions."
)

if st.button("Export All Power BI Datasets to `exports/`", type="primary"):
    train_sess = st.session_state.get("training_session")
    comp_df = build_comparison_table(train_sess["results_by_model"]) if train_sess else None
    written_files = export_power_bi_datasets(
        cleaned_df=st.session_state.get("engineered_df") if st.session_state.get("engineered_df") is not None else st.session_state.get("cleaned_df"),
        scored_df=scored_df,
        model_comparison_df=comp_df,
    )
    if written_files:
        st.success(f"Exported {len(written_files)} Power BI CSV file(s) to `exports/`:")
        for p in written_files:
            st.markdown(f"- `{p.name}`")
    else:
        st.warning("Nothing available to export yet. Clean a dataset or score predictions first.")
