"""Page 8: Explainable AI (XAI) — Global & Individual SHAP Explanations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from src.explainability import (
    SHAP_AVAILABLE,
    compute_shap_explanations,
    explain_single_instance,
    plot_global_shap_bar,
    plot_individual_shap_contributions,
    plot_shap_summary_matplotlib,
)
from src.prediction import prepare_prediction_features
from src.ui_helpers import get_active_dataset, get_active_model_bundle, render_page_header

render_page_header(
    "Explainable AI (SHAP)",
    "Understand global model behavior and individual customer churn drivers in transparent business terms.",
)

if not SHAP_AVAILABLE:
    st.error("The `shap` library is not installed. Install `shap` in your environment to run Explainable AI.")
    st.stop()

bundle = get_active_model_bundle()
if bundle is None:
    st.warning("No active trained model found. Train and save a model in **Model Training** first.")
    st.stop()

st.info(
    "**Important Analytical Note:** SHAP values measure how much each attribute shifts the model's prediction "
    "relative to the baseline average. Feature importance reflects statistical association learned by the model "
    "and is **not proof of causation**."
)

# Determine explanation dataset (prefer test set from training session, else active dataset, else background sample)
training_session = st.session_state.get("training_session")
active_df = get_active_dataset()

X_source = None
if training_session and "X_test" in training_session:
    X_source = training_session["X_test"]
elif active_df is not None:
    try:
        _, X_source = prepare_prediction_features(active_df, bundle["feature_columns"])
    except Exception:
        X_source = None

if X_source is None and bundle.get("background_sample") is not None:
    X_source = bundle["background_sample"]

if X_source is None or X_source.empty:
    st.warning("No sample data available to compute SHAP explanations. Load a dataset in **Data Management**.")
    st.stop()

tab_global, tab_individual = st.tabs(["Global Feature Importance & Summary", "Individual Customer Explanation"])

with tab_global:
    sample_size = st.slider(
        "Sample Size for Global SHAP Calculation",
        min_value=20,
        max_value=min(300, len(X_source)),
        value=min(100, len(X_source)),
        step=10,
    )
    if st.button("Compute Global SHAP Explanations", type="primary"):
        try:
            with st.spinner("Computing SHAP values..."):
                shap_res = compute_shap_explanations(bundle, X_source, max_samples=sample_size)
            st.session_state["_cached_global_shap"] = shap_res
            st.success(f"Computed SHAP explanations using **{shap_res['explainer_type']}**.")
        except Exception as exc:
            st.error(f"Could not compute SHAP values: {exc}")

    shap_res = st.session_state.get("_cached_global_shap")
    if shap_res:
        view_mode = st.radio(
            "Importance Grouping",
            options=["Aggregated Original Features", "Encoded Model Features"],
            horizontal=True,
        )
        if view_mode == "Aggregated Original Features":
            st.plotly_chart(
                plot_global_shap_bar(shap_res["grouped_importance"], feature_col="Original Feature"),
                width="stretch",
            )
            st.dataframe(shap_res["grouped_importance"], width="stretch")
        else:
            st.plotly_chart(
                plot_global_shap_bar(shap_res["encoded_importance"], feature_col="Feature"),
                width="stretch",
            )
            st.dataframe(shap_res["encoded_importance"].head(25), width="stretch")

        st.subheader("SHAP Summary Beeswarm Plot")
        try:
            fig = plot_shap_summary_matplotlib(shap_res, max_display=15)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        except Exception as exc:
            st.warning(f"Could not render SHAP beeswarm plot: {exc}")

with tab_individual:
    scored_df = st.session_state.get("bulk_prediction_df")
    eval_df = scored_df if (scored_df is not None and not scored_df.empty) else active_df

    if eval_df is None or eval_df.empty:
        st.info("Load a dataset or run bulk prediction to pick an individual customer, or run an Individual Prediction first.")
    else:
        id_col = next(
            (c for c in ["customerID", "customer_id", "customer_code", "CustomerID"] if c in eval_df.columns),
            None,
        )
        options = list(range(min(len(eval_df), 200)))
        selected_idx = st.selectbox(
            "Select Customer Record to Explain",
            options=options,
            format_func=lambda i: (
                f"{eval_df.iloc[i][id_col]} (Prob: {eval_df.iloc[i]['churn_probability']*100:.1f}%)"
                if id_col and "churn_probability" in eval_df.columns
                else (f"{eval_df.iloc[i][id_col]}" if id_col else f"Customer Row #{i}")
            ),
        )

        if st.button("Explain Selected Customer", type="primary"):
            try:
                single_raw = eval_df.iloc[[selected_idx]]
                _, X_single = prepare_prediction_features(single_raw, bundle["feature_columns"])
                exp = explain_single_instance(bundle, X_single, top_n=10)
                st.session_state["_cached_single_shap"] = exp
            except Exception as exc:
                st.error(f"Individual explanation failed: {exc}")

        single_exp = st.session_state.get("_cached_single_shap")
        if single_exp:
            st.markdown(f"**Business Summary ({single_exp['explainer_type']}):** {single_exp['summary_text']}")
            st.plotly_chart(
                plot_individual_shap_contributions(single_exp["contributions_df"]),
                width="stretch",
            )
            st.dataframe(single_exp["contributions_df"], width="stretch")
