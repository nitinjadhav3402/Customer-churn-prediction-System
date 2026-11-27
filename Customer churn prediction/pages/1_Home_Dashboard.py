"""Page 1: Home Dashboard — Executive overview, live KPIs, risk summary, and quick navigation."""

from __future__ import annotations

import importlib
import streamlit as st

import src.ui_helpers as ui_helpers
from src.eda import compute_eda_kpis, plot_churn_donut, prepare_eda_dataframe
from src.risk_classification import summarize_risk_distribution
from src.ui_helpers import (
    get_active_dataset,
    get_active_model_bundle,
    render_kpi_card,
    render_page_header,
)

if not hasattr(ui_helpers, "safe_page_link"):
    importlib.reload(ui_helpers)


def safe_page_link(page_path: str, label: str, icon: str | None = None) -> None:
    fn = getattr(ui_helpers, "safe_page_link", None)
    if fn is not None:
        fn(page_path, label=label, icon=icon)
    else:
        try:
            st.page_link(page_path, label=label, icon=icon)
        except Exception:
            st.markdown(f"**{label}** *(open from the left sidebar)*")

render_page_header(
    "Home Dashboard",
    "End-to-end Customer Churn Prediction, Explainable AI, and Retention Analytics Platform.",
)

df = get_active_dataset()
bundle = get_active_model_bundle()
target_col = st.session_state.get("target_col")
scored_df = st.session_state.get("bulk_prediction_df")

if df is None:
    st.info(
        "No dataset is currently loaded. Start in **Data Management** to upload your CSV/Excel customer dataset "
        "(such as the IBM Telco Customer Churn dataset) or load the clearly labeled sample demonstration dataset."
    )
    st.subheader("Platform Modules (All 12 Functionalities)")
    c1, c2, c3 = st.columns(3)
    with c1:
        safe_page_link("pages/2_Data_Management.py", label="2. Data Management", icon=":material/database:")
        st.caption("Upload CSV/Excel, audit quality, clean data, and engineer features.")
        safe_page_link("pages/3_Exploratory_Data_Analysis.py", label="3. Exploratory Data Analysis", icon=":material/analytics:")
        st.caption("Interactive demographics, churn drivers, and financial charts.")
        safe_page_link("pages/4_Model_Training.py", label="4. Model Training", icon=":material/model_training:")
        st.caption("Train & compare 6 ML algorithms with CV & SMOTE/class weights.")
        safe_page_link("pages/5_Model_Performance.py", label="5. Model Performance", icon=":material/monitoring:")
        st.caption("Confusion matrix, ROC/PR curves, and classification reports.")
    with c2:
        safe_page_link("pages/6_Churn_Prediction.py", label="6. Customer Churn Prediction", icon=":material/online_prediction:")
        st.caption("Predict churn for individual customers or bulk CSV/Excel files.")
        safe_page_link("pages/7_Risk_Analysis.py", label="7. Customer Risk Analysis", icon=":material/warning:")
        st.caption("Segment Low, Medium, and High risk customers with custom thresholds.")
        safe_page_link("pages/8_Explainable_AI.py", label="8. Explainable AI (SHAP)", icon=":material/psychology:")
        st.caption("Global importance, beeswarm plots, and per-customer churn drivers.")
        safe_page_link("pages/9_Retention_Recommendations.py", label="9. Retention Recommendations", icon=":material/loyalty:")
        st.caption("Prioritized rule-based retention playbooks and action plans.")
    with c3:
        safe_page_link("pages/10_Business_Analytics.py", label="10. Business Analytics", icon=":material/trending_up:")
        st.caption("Observed revenue, MRR at risk, segmentation, and Power BI exports.")
        safe_page_link("pages/11_Prediction_History.py", label="11. Prediction History", icon=":material/history:")
        st.caption("MySQL prediction logs, customer CRUD records, and session history.")
        safe_page_link("pages/12_Settings.py", label="12. Settings", icon=":material/settings:")
        st.caption("MySQL connection status, risk thresholds, and model metadata.")
else:
    kpis = compute_eda_kpis(df, target_col=target_col)
    if st.session_state.get("is_sample_demo"):
        st.warning(
            "Currently viewing **Sample Demonstration Data** (synthetic Telco-format records). "
            "Upload your real dataset in **Data Management** for production analysis."
        )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", "Active records in workspace", "blue")
    with col2:
        if kpis["has_target"]:
            render_kpi_card(
                "Observed Churn Rate",
                f"{kpis['churn_rate_pct']:.1f}%",
                f"{kpis['churned_customers']:,} churned / {kpis['retained_customers']:,} retained",
                "red",
            )
        else:
            render_kpi_card("Observed Churn Rate", "N/A", "No target column selected", "amber")
    with col3:
        render_kpi_card(
            "Observed Monthly Revenue",
            f"${kpis['monthly_revenue']:,.0f}",
            f"Avg ${kpis['avg_monthly_charges']:,.2f} / customer",
            "green",
        )
    with col4:
        if bundle:
            m = bundle.get("metrics", {})
            render_kpi_card(
                "Active ML Model",
                bundle.get("model_name", "Model"),
                f"F1: {m.get('f1_score', 0):.3f} | AUC: {m.get('roc_auc', 0):.3f}",
                "purple",
            )
        else:
            render_kpi_card("Active ML Model", "Not Trained", "Train in Model Training page", "amber")

    st.write("")
    left, right = st.columns([1.2, 1])

    with left:
        if kpis["has_target"]:
            eda_df = prepare_eda_dataframe(df, target_col=target_col)
            st.plotly_chart(plot_churn_donut(eda_df), width="stretch")
        else:
            st.info("Select a churn target column in **Data Management** to view observed churn distribution.")

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Scored Risk Summary")
        if scored_df is not None and not scored_df.empty:
            risk_sum = summarize_risk_distribution(scored_df)
            r1, r2, r3 = st.columns(3)
            r1.metric("High Risk", f"{risk_sum['high_count']:,}", f"{risk_sum['high_pct']}%")
            r2.metric("Medium Risk", f"{risk_sum['medium_count']:,}", f"{risk_sum['medium_pct']}%")
            r3.metric("Low Risk", f"{risk_sum['low_count']:,}", f"{risk_sum['low_pct']}%")
            st.caption(
                f"Based on {risk_sum['total']:,} scored customers with thresholds: "
                f"Low < {st.session_state['low_risk_max']*100:.0f}%, High >= {st.session_state['high_risk_min']*100:.0f}%."
            )
        else:
            st.info(
                "No bulk risk predictions have been scored yet. Run bulk scoring in **Customer Churn Prediction** "
                "to populate live Low / Medium / High risk counts."
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Quick Navigation")
        n1, n2 = st.columns(2)
        with n1:
            safe_page_link("pages/2_Data_Management.py", label="Data Management", icon=":material/database:")
            safe_page_link("pages/3_Exploratory_Data_Analysis.py", label="Exploratory Analysis", icon=":material/analytics:")
            safe_page_link("pages/4_Model_Training.py", label="Model Training", icon=":material/model_training:")
            safe_page_link("pages/5_Model_Performance.py", label="Model Performance", icon=":material/monitoring:")
        with n2:
            safe_page_link("pages/6_Churn_Prediction.py", label="Churn Prediction", icon=":material/online_prediction:")
            safe_page_link("pages/7_Risk_Analysis.py", label="Risk Analysis", icon=":material/warning:")
            safe_page_link("pages/8_Explainable_AI.py", label="Explainable AI", icon=":material/psychology:")
            safe_page_link("pages/9_Retention_Recommendations.py", label="Retention Plans", icon=":material/loyalty:")
        st.markdown("</div>", unsafe_allow_html=True)
