"""Page 4: Model Training — Stratified Split, Class Imbalance Handling, Cross-Validation & Saving."""

from __future__ import annotations

import streamlit as st

from src.data_cleaning import clean_dataset, detect_id_column, detect_target_column
from src.feature_engineering import engineer_features
from src.model_evaluation import build_comparison_table
from src.model_training import (
    AVAILABLE_ALGORITHMS,
    IMBLEARN_AVAILABLE,
    XGBOOST_AVAILABLE,
    list_saved_models,
    load_model_bundle,
    save_model_bundle,
    train_and_evaluate_models,
)
from src.database_operations import save_model_metadata_to_db
from src.ui_helpers import get_active_dataset, render_page_header

render_page_header(
    "Model Training & Selection",
    "Train and compare 6 ML algorithms with stratified splitting, leak-free pipelines, and class-imbalance handling.",
)

df = get_active_dataset()
if df is None:
    st.warning("No dataset loaded yet. Please upload or load a dataset in **Data Management** first.")
    st.stop()

target_col = st.session_state.get("target_col") or detect_target_column(df)
id_col = st.session_state.get("id_col") or detect_id_column(df)

if not target_col or target_col not in df.columns:
    st.error("Target churn column is not configured. Select it in **Data Management** before training models.")
    st.stop()

# Dependency visibility
dep_cols = st.columns(2)
with dep_cols[0]:
    if XGBOOST_AVAILABLE:
        st.success("XGBoost is available.")
    else:
        st.warning("XGBoost is not installed; other 5 algorithms remain available.")
with dep_cols[1]:
    if IMBLEARN_AVAILABLE:
        st.success("SMOTE (`imbalanced-learn`) is available inside training pipelines.")
    else:
        st.info("`imbalanced-learn` not installed; class-weight balancing will be used instead of SMOTE.")

st.subheader("1. Training Configuration")

c1, c2, c3 = st.columns(3)
with c1:
    default_algos = [a for a in AVAILABLE_ALGORITHMS if a != "XGBoost" or XGBOOST_AVAILABLE]
    selected_algos = st.multiselect(
        "Select Algorithms to Train",
        options=AVAILABLE_ALGORITHMS,
        default=default_algos,
    )
    imbalance_strategy = st.selectbox(
        "Class Imbalance Strategy",
        options=["class_weight", "smote", "none"],
        format_func=lambda x: {
            "class_weight": "Balanced Class Weights (Recommended)",
            "smote": "SMOTE (Inside CV/Train Pipeline Only)",
            "none": "None (Standard Unweighted)",
        }[x],
    )

with c2:
    test_size = st.slider("Test Set Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0
    cv_folds = st.slider("Stratified CV Folds", min_value=3, max_value=10, value=5)

with c3:
    selection_metric = st.selectbox(
        "Best Model Selection Criterion",
        options=[
            "Composite (F1 + Recall + ROC-AUC)",
            "F1-Score",
            "Recall",
            "ROC-AUC",
            "PR-AUC",
        ],
        help="Avoids selecting purely on accuracy, which can mislead on imbalanced churn datasets.",
    )
    tune_hp = st.checkbox(
        "Enable Hyperparameter Tuning (RandomizedSearchCV)",
        value=False,
        help="Tunes key hyperparameters inside training CV folds (keeps test set completely untouched).",
    )
    auto_clean_eng = st.checkbox(
        "Ensure cleaning & feature engineering applied before training",
        value=True,
    )

if st.button("Train & Compare Selected Models", type="primary", width="stretch"):
    if not selected_algos:
        st.error("Please select at least one algorithm.")
    else:
        progress_bar = st.progress(0)
        status_text = st.empty()
        try:
            train_df = df.copy()
            if auto_clean_eng:
                if st.session_state.get("cleaned_df") is None:
                    train_df, rep = clean_dataset(train_df, target_col=target_col, id_col=id_col)
                    st.session_state["cleaned_df"] = train_df
                    st.session_state["cleaning_report"] = rep
                else:
                    train_df = st.session_state["cleaned_df"].copy()

                if st.session_state.get("engineered_df") is None:
                    train_df, created = engineer_features(train_df)
                    st.session_state["engineered_df"] = train_df
                    st.session_state["engineered_features_list"] = created
                else:
                    train_df = st.session_state["engineered_df"].copy()

            def _on_progress(algo_name: str, idx: int, total: int):
                status_text.info(f"Training **{algo_name}** ({idx}/{total})...")
                progress_bar.progress(int((idx - 1) / total * 100))

            session = train_and_evaluate_models(
                df=train_df,
                selected_algorithms=selected_algos,
                target_col=target_col,
                id_col=id_col,
                test_size=test_size,
                cv_folds=cv_folds,
                imbalance_strategy=imbalance_strategy,
                tune_hyperparameters=tune_hp,
                selection_metric=selection_metric,
                progress_callback=_on_progress,
            )
            progress_bar.progress(100)
            session["is_sample_demo"] = bool(st.session_state.get("is_sample_demo", False))
            status_text.success(
                f"Training complete! Best model by {selection_metric}: **{session['best_model_name']}** "
                f"(Version `{session['model_version']}`)."
            )
            st.session_state["training_session"] = session

            for w in session.get("warnings", []):
                st.warning(w)
        except Exception as exc:
            st.error(f"Model training failed: {exc}")

training_session = st.session_state.get("training_session")
if training_session:
    st.markdown("---")
    st.subheader("2. Training Results & Model Persistence")
    st.caption(
        f"Train rows: {training_session['train_rows']:,} ({training_session['train_churn_rate']}% churn) · "
        f"Test rows: {training_session['test_rows']:,} ({training_session['test_churn_rate']}% churn) · "
        f"Features: {len(training_session['feature_columns'])}"
    )

    comp_df = build_comparison_table(training_session["results_by_model"])
    st.dataframe(comp_df, width="stretch")

    s1, s2 = st.columns([2, 1])
    with s1:
        algo_names = list(training_session["results_by_model"].keys())
        default_idx = algo_names.index(training_session["best_model_name"])
        chosen_to_save = st.selectbox("Select Model to Activate & Save (joblib)", options=algo_names, index=default_idx)
    with s2:
        st.write("")
        st.write("")
        if st.button("Save & Activate Selected Model", type="primary", width="stretch"):
            try:
                artifact_path, meta = save_model_bundle(training_session, model_name=chosen_to_save)
                bundle = load_model_bundle(artifact_path)
                st.session_state["active_model_bundle"] = bundle
                st.success(f"Saved `{artifact_path.name}` and set **{chosen_to_save}** as active model.")

                # Optionally sync metadata to MySQL if configured
                db_ok, db_msg = save_model_metadata_to_db(bundle)
                if db_ok:
                    st.info(db_msg)
            except Exception as exc:
                st.error(f"Could not save model: {exc}")

st.markdown("---")
st.subheader("3. Saved Model Registry (`models/`)")
saved_models = list_saved_models()
if saved_models:
    for item in saved_models[:8]:
        c_left, c_right = st.columns([3.5, 1])
        m = item.get("metrics", {})
        with c_left:
            st.markdown(
                f"**{item.get('model_name')}** (`{item.get('model_version')}`) — "
                f"F1: `{m.get('f1_score', 0):.4f}` · Recall: `{m.get('recall', 0):.4f}` · "
                f"ROC-AUC: `{m.get('roc_auc', 0):.4f}` · Features: `{item.get('feature_count')}`"
            )
        with c_right:
            if item.get("artifact_exists"):
                if st.button("Load", key=f"load_{item['model_version']}_{item['model_name']}"):
                    try:
                        st.session_state["active_model_bundle"] = load_model_bundle(item["artifact_path"])
                        st.success(f"Loaded `{item['model_name']}` ({item['model_version']}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Load error: {exc}")
            else:
                st.caption("Artifact file missing")
else:
    st.info("No saved models in `models/` yet. Train and save a model above.")
