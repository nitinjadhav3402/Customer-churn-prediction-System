"""Page 3: Exploratory Data Analysis — Interactive Customer, Churn, and Financial Analytics."""

from __future__ import annotations

import streamlit as st

from src.eda import (
    compute_eda_kpis,
    plot_categorical_churn_rate,
    plot_churn_donut,
    plot_churn_rate_bar,
    plot_correlation_heatmap,
    plot_numeric_distribution,
    plot_revenue_comparison,
    plot_scatter_tenure_charges,
    prepare_eda_dataframe,
)
from src.ui_helpers import get_active_dataset, render_kpi_card, render_page_header

render_page_header(
    "Exploratory Data Analysis (EDA)",
    "Interactive customer demographics, churn drivers, and observed financial metrics.",
)

df = get_active_dataset()
target_col = st.session_state.get("target_col")

if df is None:
    st.warning("No dataset loaded yet. Please upload or load a dataset in **Data Management** first.")
    st.stop()

# Sidebar / Inline Filters
with st.expander("Filter EDA Dataset", expanded=True):
    f1, f2, f3 = st.columns(3)
    filtered = df.copy()
    with f1:
        if "Contract" in filtered.columns:
            contracts = sorted(filtered["Contract"].dropna().astype(str).unique().tolist())
            sel_contracts = st.multiselect("Contract Type", contracts, default=contracts)
            if sel_contracts:
                filtered = filtered[filtered["Contract"].astype(str).isin(sel_contracts)]
    with f2:
        if "InternetService" in filtered.columns:
            inets = sorted(filtered["InternetService"].dropna().astype(str).unique().tolist())
            sel_inets = st.multiselect("Internet Service", inets, default=inets)
            if sel_inets:
                filtered = filtered[filtered["InternetService"].astype(str).isin(sel_inets)]
    with f3:
        if "tenure" in filtered.columns and not filtered.empty:
            min_t = int(filtered["tenure"].min())
            max_t = int(filtered["tenure"].max())
            if min_t < max_t:
                t_range = st.slider("Tenure (Months)", min_t, max_t, (min_t, max_t))
                filtered = filtered[(filtered["tenure"] >= t_range[0]) & (filtered["tenure"] <= t_range[1])]

if filtered.empty:
    st.warning("No records match the current filter criteria.")
    st.stop()

kpis = compute_eda_kpis(filtered, target_col=target_col)
eda_df = prepare_eda_dataframe(filtered, target_col=target_col)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Filtered Customers", f"{kpis['total_customers']:,}", "Matching current filters", "blue")
with c2:
    render_kpi_card(
        "Churned Customers",
        f"{kpis['churned_customers']:,}" if kpis["has_target"] else "N/A",
        f"Churn Rate: {kpis['churn_rate_pct']:.2f}%" if kpis["has_target"] else "Target column required",
        "red",
    )
with c3:
    render_kpi_card(
        "Retained Customers",
        f"{kpis['retained_customers']:,}" if kpis["has_target"] else "N/A",
        f"Retention Rate: {kpis['retention_rate_pct']:.2f}%" if kpis["has_target"] else "Target column required",
        "green",
    )
with c4:
    render_kpi_card(
        "Avg Monthly Charges",
        f"${kpis['avg_monthly_charges']:,.2f}",
        f"Monthly Revenue: ${kpis['monthly_revenue']:,.0f}",
        "purple",
    )

st.write("")
tab_demo, tab_churn, tab_fin, tab_corr = st.tabs(
    ["Customer Demographics", "Churn Drivers", "Financial & Revenue Analysis", "Correlations & Tenure"]
)

with tab_demo:
    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(plot_churn_donut(eda_df), width="stretch")
    with d2:
        if "gender" in eda_df.columns:
            st.plotly_chart(plot_categorical_churn_rate(eda_df, "gender", "Churn by Gender"), width="stretch")

    d3, d4 = st.columns(2)
    with d3:
        if "SeniorCitizen" in eda_df.columns:
            tmp = eda_df.copy()
            tmp["SeniorCitizen"] = tmp["SeniorCitizen"].map({1: "Senior Citizen", 0: "Non-Senior"}).fillna(tmp["SeniorCitizen"].astype(str))
            st.plotly_chart(plot_categorical_churn_rate(tmp, "SeniorCitizen", "Churn by Senior Citizen Status"), width="stretch")
    with d4:
        if "Dependents" in eda_df.columns:
            st.plotly_chart(plot_categorical_churn_rate(eda_df, "Dependents", "Churn by Dependents Status"), width="stretch")

with tab_churn:
    ch1, ch2 = st.columns(2)
    with ch1:
        if "Contract" in eda_df.columns:
            st.plotly_chart(plot_churn_rate_bar(eda_df, "Contract", "Churn Rate (%) by Contract Type"), width="stretch")
    with ch2:
        if "PaymentMethod" in eda_df.columns:
            st.plotly_chart(plot_churn_rate_bar(eda_df, "PaymentMethod", "Churn Rate (%) by Payment Method"), width="stretch")

    ch3, ch4 = st.columns(2)
    with ch3:
        if "InternetService" in eda_df.columns:
            st.plotly_chart(plot_categorical_churn_rate(eda_df, "InternetService", "Churn by Internet Service"), width="stretch")
    with ch4:
        if "tenure_group" in eda_df.columns:
            st.plotly_chart(plot_churn_rate_bar(eda_df, "tenure_group", "Churn Rate (%) by Tenure Group"), width="stretch")
        elif "tenure" in eda_df.columns:
            st.plotly_chart(plot_numeric_distribution(eda_df, "tenure", "histogram", "Tenure Distribution by Churn"), width="stretch")

with tab_fin:
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        st.plotly_chart(plot_revenue_comparison(eda_df), width="stretch")
    with f_col2:
        if "MonthlyCharges" in eda_df.columns:
            st.plotly_chart(plot_numeric_distribution(eda_df, "MonthlyCharges", "box", "Monthly Charges Box Plot by Churn"), width="stretch")

    f_col3, f_col4 = st.columns(2)
    with f_col3:
        if "MonthlyCharges" in eda_df.columns:
            st.plotly_chart(plot_numeric_distribution(eda_df, "MonthlyCharges", "histogram", "Monthly Charges Histogram"), width="stretch")
    with f_col4:
        if "TotalCharges" in eda_df.columns:
            st.plotly_chart(plot_numeric_distribution(eda_df, "TotalCharges", "box", "Total Charges Box Plot by Churn"), width="stretch")

with tab_corr:
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        st.plotly_chart(plot_correlation_heatmap(filtered), width="stretch")
    with c_col2:
        st.plotly_chart(plot_scatter_tenure_charges(eda_df), width="stretch")
