"""Page 5: Model Performance — Metrics, Confusion Matrix, ROC & PR Curves, and Report."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.model_evaluation import (
    METRIC_EXPLANATIONS,
    build_comparison_table,
    plot_confusion_matrix_heatmap,
    plot_model_comparison_bar,
    plot_pr_curves,
    plot_roc_curves,
)
from src.ui_helpers import get_active_model_bundle, render_kpi_card, render_page_header

render_page_header(
    "Model Performance Dashboard",
    "Evaluate trained models using untouched test-set metrics, confusion matrices, ROC/PR curves, and classification reports.",
)

training_session = st.session_state.get("training_session")
active_bundle = get_active_model_bundle()

if not training_session and not active_bundle:
    st.warning("No trained model results available yet. Train a model in **Model Training** first.")
    st.stop()

if training_session:
    results_by_model = training_session["results_by_model"]
    comp_df = build_comparison_table(results_by_model)
    best_name = training_session["best_model_name"]

    st.subheader("1. Multi-Model Comparison (Untouched Test Set)")
    st.success(
        f"Recommended Best Model ({training_session['selection_metric']}): **{best_name}**"
    )
    st.dataframe(comp_df, width="stretch")
    st.plotly_chart(plot_model_comparison_bar(comp_df), width="stretch")

    c_roc, c_pr = st.columns(2)
    with c_roc:
        st.plotly_chart(plot_roc_curves(results_by_model), width="stretch")
    with c_pr:
        st.plotly_chart(plot_pr_curves(results_by_model), width="stretch")

    st.markdown("---")
    st.subheader("2. Detailed Model Inspection")
    model_names = list(results_by_model.keys())
    selected_model = st.selectbox(
        "Inspect Algorithm",
        options=model_names,
        index=model_names.index(best_name),
    )
    selected_entry = results_by_model[selected_model]
    m = selected_entry["metrics"]
else:
    # Fallback when a saved model was loaded from disk in a fresh session
    selected_model = f"{active_bundle['model_name']} ({active_bundle['model_version']})"
    m = active_bundle.get("metrics", {})
    selected_entry = {"cv_score": active_bundle.get("cv_score", 0.0), "best_params": active_bundle.get("best_params", {})}
    st.info(f"Showing persisted test-set evaluation metrics for loaded model **{selected_model}**.")

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Accuracy", f"{m.get('accuracy', 0):.4f}", "", "neutral")
with k2:
    render_kpi_card("Precision", f"{m.get('precision', 0):.4f}", "", "blue")
with k3:
    render_kpi_card("Recall", f"{m.get('recall', 0):.4f}", "", "purple")
with k4:
    render_kpi_card("F1-Score", f"{m.get('f1_score', 0):.4f}", "", "green")
with k5:
    render_kpi_card("ROC-AUC", f"{m.get('roc_auc', 0):.4f}", f"PR-AUC: {m.get('pr_auc', 0):.4f}", "amber")

st.write("")
cm_col, rep_col = st.columns([1, 1.2])
with cm_col:
    cm = m.get("confusion_matrix")
    if cm:
        st.plotly_chart(plot_confusion_matrix_heatmap(cm, selected_model), width="stretch")

with rep_col:
    st.markdown("**Classification Report**")
    rep_dict = m.get("classification_report", {})
    if rep_dict:
        rep_df = pd.DataFrame(rep_dict).T.round(4)
        st.dataframe(rep_df, width="stretch")
    if selected_entry.get("best_params"):
        st.markdown("**Tuned Hyperparameters**")
        st.json(selected_entry["best_params"])

with st.expander("Metric Definitions (Plain Business Language)", expanded=False):
    for metric_name, desc in METRIC_EXPLANATIONS.items():
        st.markdown(f"- **{metric_name}:** {desc}")
