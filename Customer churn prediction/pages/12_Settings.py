"""Page 12: Settings — MySQL Status, Risk Thresholds, Model Info, and System Diagnostics."""

from __future__ import annotations

import streamlit as st

from config.config import APP_VERSION
from config.database import get_database_config, test_connection
from src.database_operations import initialize_database_tables
from src.explainability import SHAP_AVAILABLE
from src.model_training import IMBLEARN_AVAILABLE, XGBOOST_AVAILABLE
from src.risk_classification import apply_risk_classification
from src.ui_helpers import get_active_model_bundle, render_page_header

render_page_header(
    "Settings & System Configuration",
    "Inspect MySQL database status, configure risk probability thresholds, and review active ML configuration.",
)

tab_db, tab_risk, tab_sys = st.tabs(["MySQL Database Configuration", "Risk & Retention Thresholds", "Model & System Info"])

with tab_db:
    cfg = get_database_config()
    summary = cfg.masked_summary()

    st.subheader("Environment-Based MySQL Status")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"- **Configured:** `{summary['configured']}`")
        st.markdown(f"- **Host:** `{summary['host']}`")
        st.markdown(f"- **Port:** `{summary['port']}`")
    with c2:
        st.markdown(f"- **User:** `{summary['user']}`")
        st.markdown(f"- **Database:** `{summary['database']}`")
        st.markdown(f"- **Password Loaded:** `{summary['password_set']}`")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Test MySQL Connection", type="primary", width="stretch"):
            ok, msg = test_connection()
            if ok:
                st.success(msg)
            else:
                st.error(msg)
    with b2:
        if st.button("Initialize / Verify MySQL Tables", width="stretch"):
            ok, msg = initialize_database_tables()
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    with st.expander("MySQL Setup Instructions", expanded=not summary["configured"]):
        st.markdown(
            """
            1. Copy `.env.example` to `.env` in the project root.
            2. Fill in your MySQL credentials (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`).
            3. Create the schema by running `database/schema.sql` in MySQL Workbench / CLI, **or** click **Initialize / Verify MySQL Tables** above after creating the empty database.
            4. Restart the Streamlit app so environment variables reload.
            """
        )

with tab_risk:
    st.subheader("Churn Risk Classification Thresholds")
    low_pct = st.slider(
        "Low Risk Upper Bound (Below %)",
        min_value=10,
        max_value=50,
        value=int(st.session_state["low_risk_max"] * 100),
        step=5,
    )
    high_pct = st.slider(
        "High Risk Lower Bound (% and Above)",
        min_value=50,
        max_value=90,
        value=int(st.session_state["high_risk_min"] * 100),
        step=5,
    )
    if st.button("Save Risk Thresholds", type="primary"):
        if low_pct >= high_pct:
            st.error("Low-risk threshold must be strictly less than High-risk threshold.")
        else:
            st.session_state["low_risk_max"] = low_pct / 100.0
            st.session_state["high_risk_min"] = high_pct / 100.0
            scored = st.session_state.get("bulk_prediction_df")
            if scored is not None and not scored.empty:
                st.session_state["bulk_prediction_df"] = apply_risk_classification(
                    scored,
                    low_risk_max=st.session_state["low_risk_max"],
                    high_risk_min=st.session_state["high_risk_min"],
                )
            st.success(
                f"Updated thresholds: Low < {low_pct}%, Medium {low_pct}%–<{high_pct}%, High >= {high_pct}%."
            )

with tab_sys:
    st.subheader("Active Model & Runtime Capabilities")
    bundle = get_active_model_bundle()
    if bundle:
        st.json(
            {
                "model_name": bundle.get("model_name"),
                "model_version": bundle.get("model_version"),
                "algorithm": bundle.get("algorithm"),
                "trained_at": bundle.get("trained_at"),
                "imbalance_strategy": bundle.get("imbalance_strategy"),
                "feature_count": len(bundle.get("feature_columns", [])),
                "metrics": {
                    k: v
                    for k, v in bundle.get("metrics", {}).items()
                    if k in {"accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"}
                },
            }
        )
    else:
        st.info("No active model loaded.")

    st.markdown("**Installed Optional Libraries:**")
    st.markdown(f"- Application Version: `{APP_VERSION}`")
    st.markdown(f"- XGBoost Available: `{XGBOOST_AVAILABLE}`")
    st.markdown(f"- SHAP Available: `{SHAP_AVAILABLE}`")
    st.markdown(f"- imbalanced-learn (SMOTE) Available: `{IMBLEARN_AVAILABLE}`")
