"""
Shared Streamlit UI components, session state initialization, CSS loading,
and Power BI export utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from config.config import (
    ASSETS_DIR,
    DEFAULT_HIGH_RISK_MIN,
    DEFAULT_LOW_RISK_MAX,
    DEFAULT_RETENTION_CONFIG,
    EXPORTS_DIR,
)
from src.model_training import list_saved_models, load_model_bundle


def load_custom_css() -> None:
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize global session state keys cleanly without overwriting existing user data."""
    defaults = {
        "raw_df": None,
        "cleaned_df": None,
        "engineered_df": None,
        "dataset_meta": None,
        "is_sample_demo": False,
        "target_col": None,
        "id_col": None,
        "cleaning_report": None,
        "engineered_features_list": [],
        "training_session": None,
        "active_model_bundle": None,
        "last_individual_prediction": None,
        "bulk_prediction_df": None,
        "local_prediction_history": [],
        "low_risk_max": DEFAULT_LOW_RISK_MAX,
        "high_risk_min": DEFAULT_HIGH_RISK_MIN,
        "retention_config": DEFAULT_RETENTION_CONFIG.copy(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Auto-load latest saved model if one exists on disk and none is loaded yet
    if st.session_state["active_model_bundle"] is None:
        saved = list_saved_models()
        if any(m.get("artifact_exists") for m in saved):
            try:
                st.session_state["active_model_bundle"] = load_model_bundle()
            except Exception:
                pass


def safe_page_link(page_path: str, label: str, icon: Optional[str] = None) -> None:
    """Render st.page_link when running via st.navigation, with safe fallback if run directly."""
    try:
        st.page_link(page_path, label=label, icon=icon)
    except Exception:
        st.markdown(f"**{label}** *(open from the left sidebar)*")


def render_page_header(title: str, subtitle: str) -> None:
    # Ensure state & styling are initialized even if a page in pages/ is opened directly
    init_session_state()
    load_custom_css()
    st.markdown(
        f"""
        <div class="saas-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", accent: str = "blue") -> None:
    accent_cls = f"kpi-accent-{accent}"
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(risk_category: str) -> str:
    cls = {
        "Low Risk": "risk-low",
        "Medium Risk": "risk-medium",
        "High Risk": "risk-high",
    }.get(risk_category, "risk-low")
    return f'<span class="risk-badge {cls}">{risk_category}</span>'


def get_active_dataset() -> Optional[pd.DataFrame]:
    """Return the most processed dataset currently available in session state."""
    for key in ("engineered_df", "cleaned_df", "raw_df"):
        df = st.session_state.get(key)
        if df is not None and not df.empty:
            return df
    return None


def get_active_model_bundle() -> Optional[dict[str, Any]]:
    return st.session_state.get("active_model_bundle")


def render_sidebar_status() -> None:
    """Display compact live workspace status in the sidebar."""
    with st.sidebar:
        st.markdown("---")
        st.markdown("### Workspace Status")
        df = get_active_dataset()
        if df is not None:
            src_label = "Sample Demo Data" if st.session_state.get("is_sample_demo") else "Uploaded Dataset"
            st.markdown(
                f'<span class="status-pill status-ok">Dataset: {len(df):,} rows ({src_label})</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill status-warn">Dataset: Not Loaded</span>',
                unsafe_allow_html=True,
            )

        st.write("")
        bundle = get_active_model_bundle()
        if bundle is not None:
            st.markdown(
                f'<span class="status-pill status-ok">Model: {bundle.get("model_name")} ({bundle.get("model_version")})</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill status-warn">Model: Not Trained</span>',
                unsafe_allow_html=True,
            )


def export_power_bi_datasets(
    cleaned_df: Optional[pd.DataFrame] = None,
    scored_df: Optional[pd.DataFrame] = None,
    model_comparison_df: Optional[pd.DataFrame] = None,
    exports_dir: Path = EXPORTS_DIR,
) -> list[Path]:
    """
    Export clean, Power BI-ready CSV datasets to `exports/`.
    Returns list of written file paths.
    """
    exports_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if cleaned_df is not None and not cleaned_df.empty:
        clean_path = exports_dir / "powerbi_clean_customers.csv"
        cleaned_df.to_csv(clean_path, index=False)
        written.append(clean_path)

        # Customer segmentation summary export
        seg_cols = [c for c in ["Contract", "InternetService", "PaymentMethod", "tenure_group", "customer_value_segment"] if c in cleaned_df.columns]
        if seg_cols:
            agg_dict = {}
            if "MonthlyCharges" in cleaned_df.columns:
                agg_dict["Avg_MonthlyCharges"] = ("MonthlyCharges", "mean")
                agg_dict["Total_Monthly_Revenue"] = ("MonthlyCharges", "sum")
            if "TotalCharges" in cleaned_df.columns:
                agg_dict["Total_Historical_Revenue"] = ("TotalCharges", "sum")
            agg_dict["Customer_Count"] = (seg_cols[0], "count")
            seg_df = cleaned_df.groupby(seg_cols, dropna=False).agg(**agg_dict).reset_index()
            seg_path = exports_dir / "powerbi_customer_segmentation.csv"
            seg_df.to_csv(seg_path, index=False)
            written.append(seg_path)

    if scored_df is not None and not scored_df.empty:
        pred_path = exports_dir / "powerbi_prediction_results.csv"
        scored_df.to_csv(pred_path, index=False)
        written.append(pred_path)

        # Churn & risk analysis export
        group_cols = [c for c in ["risk_category", "Contract", "PaymentMethod"] if c in scored_df.columns]
        if group_cols:
            risk_summary = (
                scored_df.groupby(group_cols, dropna=False)
                .agg(
                    Customers=("churn_probability", "count"),
                    Avg_Churn_Probability=("churn_probability", "mean"),
                    Monthly_Spend=("MonthlyCharges", "sum") if "MonthlyCharges" in scored_df.columns else ("churn_probability", "count"),
                )
                .reset_index()
            )
            churn_analysis_path = exports_dir / "powerbi_churn_risk_analysis.csv"
            risk_summary.to_csv(churn_analysis_path, index=False)
            written.append(churn_analysis_path)

    if model_comparison_df is not None and not model_comparison_df.empty:
        perf_path = exports_dir / "powerbi_model_performance.csv"
        model_comparison_df.to_csv(perf_path, index=False)
        written.append(perf_path)

    return written
