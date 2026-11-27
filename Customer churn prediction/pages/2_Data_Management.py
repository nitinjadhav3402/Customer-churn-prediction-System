"""Page 2: Data Management — Upload, Audit, Clean, Feature Engineer, and Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_MB
from src.data_cleaning import (
    DataValidationError,
    audit_dataset,
    clean_dataset,
    detect_id_column,
    detect_target_column,
    validate_and_load_file,
)
from src.data_processing import generate_sample_telco_dataset, infer_feature_types
from src.feature_engineering import engineer_features, get_feature_engineering_docs
from src.prediction import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from src.ui_helpers import render_kpi_card, render_page_header

render_page_header(
    "Data Management",
    "Upload CSV/Excel datasets, inspect data quality, perform transparent cleaning, and engineer leak-free features.",
)

# 1. Dataset Upload / Demo Loader
with st.container():
    st.subheader("1. Upload Dataset")
    up_col, demo_col = st.columns([2.2, 1])

    with up_col:
        uploaded_file = st.file_uploader(
            f"Upload customer dataset ({', '.join(ALLOWED_EXTENSIONS)} · max {MAX_UPLOAD_MB} MB)",
            type=["csv", "xlsx", "xls"],
            help="Supports IBM Telco Customer Churn CSV/Excel or custom tabular churn datasets.",
        )
        if uploaded_file is not None:
            file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("_last_uploaded_sig") != file_sig:
                try:
                    raw_df, meta = validate_and_load_file(uploaded_file)
                    st.session_state["raw_df"] = raw_df
                    st.session_state["cleaned_df"] = None
                    st.session_state["engineered_df"] = None
                    st.session_state["cleaning_report"] = None
                    st.session_state["engineered_features_list"] = []
                    st.session_state["dataset_meta"] = meta
                    st.session_state["is_sample_demo"] = False
                    st.session_state["target_col"] = detect_target_column(raw_df)
                    st.session_state["id_col"] = detect_id_column(raw_df)
                    st.session_state["_last_uploaded_sig"] = file_sig
                    st.success(
                        f"Loaded `{meta['filename']}` ({meta['rows']:,} rows × {meta['columns']} columns)."
                    )
                except DataValidationError as exc:
                    st.error(f"Upload validation error: {exc}")

    with demo_col:
        st.markdown("**Testing without a file?**")
        st.caption(
            "Load a clearly labeled **synthetic demonstration dataset** matching the IBM Telco schema "
            "(includes realistic blank `TotalCharges` and duplicate rows for testing cleaning)."
        )
        if st.button("Load Sample Demo Dataset", width="stretch"):
            demo_df = generate_sample_telco_dataset(n_rows=1200, random_state=42)
            st.session_state["raw_df"] = demo_df
            st.session_state["cleaned_df"] = None
            st.session_state["engineered_df"] = None
            st.session_state["cleaning_report"] = None
            st.session_state["engineered_features_list"] = []
            st.session_state["dataset_meta"] = {
                "filename": "synthetic_telco_demo.csv",
                "rows": int(demo_df.shape[0]),
                "columns": int(demo_df.shape[1]),
            }
            st.session_state["is_sample_demo"] = True
            st.session_state["target_col"] = detect_target_column(demo_df)
            st.session_state["id_col"] = detect_id_column(demo_df)
            st.session_state["_last_uploaded_sig"] = "sample_demo"
            st.success("Loaded synthetic demonstration dataset (1,202 rows). Original raw data is preserved.")

raw_df = st.session_state.get("raw_df")
if raw_df is None:
    st.info("Upload a CSV/Excel dataset or load the synthetic demo dataset above to inspect and clean your data.")
    st.stop()

# 2. Raw Dataset Overview & Column Selection
st.markdown("---")
st.subheader("2. Raw Dataset Inspection & Schema Configuration")

cols_list = list(raw_df.columns)
detected_target = st.session_state.get("target_col") or detect_target_column(raw_df)
detected_id = st.session_state.get("id_col") or detect_id_column(raw_df)

cfg1, cfg2 = st.columns(2)
with cfg1:
    target_options = ["(None)"] + cols_list
    target_idx = target_options.index(detected_target) if detected_target in target_options else 0
    selected_target = st.selectbox(
        "Target Churn Column",
        options=target_options,
        index=target_idx,
        help="Automatically detected when possible; override manually if your target column has a different name.",
    )
    st.session_state["target_col"] = None if selected_target == "(None)" else selected_target

with cfg2:
    id_options = ["(None)"] + cols_list
    id_idx = id_options.index(detected_id) if detected_id in id_options else 0
    selected_id = st.selectbox(
        "Customer Identifier Column (Excluded from ML Features)",
        options=id_options,
        index=id_idx,
    )
    st.session_state["id_col"] = None if selected_id == "(None)" else selected_id

audit = audit_dataset(raw_df, target_col=st.session_state["target_col"])

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Raw Rows", f"{audit['rows']:,}", f"{audit['columns']} columns", "blue")
with k2:
    render_kpi_card("Missing / Blank Cells", f"{audit['total_nulls'] + audit['total_blank_strings']:,}", f"{audit['total_nulls']} NaN + {audit['total_blank_strings']} blank strings", "amber")
with k3:
    render_kpi_card("Duplicate Rows", f"{audit['duplicate_rows']:,}", "Exact duplicate records", "purple")
with k4:
    num_f, cat_f = infer_feature_types(raw_df, target_col=st.session_state["target_col"], id_col=st.session_state["id_col"])
    render_kpi_card("Detected Features", f"{len(num_f) + len(cat_f)}", f"{len(num_f)} numeric · {len(cat_f)} categorical", "green")

tab_preview, tab_schema, tab_outliers = st.tabs(["Raw Data Preview", "Columns & Missing Values", "Outlier & Consistency Audit"])

with tab_preview:
    st.dataframe(raw_df.head(50), width="stretch")

with tab_schema:
    st.dataframe(audit["column_summary"], width="stretch")

with tab_outliers:
    if audit["inconsistencies"]:
        st.markdown("**Detected Formatting / Consistency Issues:**")
        for note in audit["inconsistencies"]:
            st.markdown(f"- {note}")
    else:
        st.success("No string whitespace or mixed-casing inconsistencies detected.")

    if not audit["outliers"].empty:
        st.markdown("**IQR Outlier Analysis (1.5 × IQR rule):**")
        st.dataframe(audit["outliers"], width="stretch")
    else:
        st.info("No continuous numerical outliers detected.")

# 3. Data Cleaning Controls
st.markdown("---")
st.subheader("3. Data Cleaning Configuration")
st.caption("Original uploaded data remains untouched in memory; cleaning produces a separate cleaned dataset.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    num_strategy = st.selectbox(
        "Missing Numerical Values",
        options=["median", "mean", "zero", "drop_rows"],
        index=0,
    )
with c2:
    cat_strategy = st.selectbox(
        "Missing Categorical Values",
        options=["mode", "missing_label", "drop_rows"],
        index=0,
    )
with c3:
    outlier_strategy = st.selectbox(
        "Outlier Handling",
        options=["none", "iqr_cap"],
        format_func=lambda x: "Keep original values (Recommended)" if x == "none" else "Cap to IQR bounds (Winsorize)",
    )
with c4:
    remove_dups = st.checkbox("Remove exact duplicate rows", value=True)
    coerce_nums = st.checkbox("Convert numeric text (e.g., TotalCharges)", value=True)

if st.button("Run Data Cleaning Pipeline", type="primary"):
    with st.spinner("Cleaning dataset..."):
        try:
            cleaned_df, report = clean_dataset(
                raw_df,
                target_col=st.session_state["target_col"],
                id_col=st.session_state["id_col"],
                missing_numeric_strategy=num_strategy,
                missing_categorical_strategy=cat_strategy,
                remove_duplicates=remove_dups,
                normalize_strings=True,
                coerce_numeric_strings=coerce_nums,
                outlier_strategy=outlier_strategy,
            )
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["engineered_df"] = None
            st.session_state["engineered_features_list"] = []
            st.session_state["cleaning_report"] = report
            st.success("Dataset cleaned successfully!")
        except Exception as exc:
            st.error(f"Cleaning failed: {exc}")

cleaning_report = st.session_state.get("cleaning_report")
cleaned_df = st.session_state.get("cleaned_df")

if cleaning_report and cleaned_df is not None:
    st.markdown("**Before vs. After Cleaning Summary**")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Rows", f"{cleaning_report['after_rows']:,}", f"{cleaning_report['after_rows'] - cleaning_report['before_rows']:+,}")
    b2.metric("Missing NaNs", f"{cleaning_report['after_nulls']:,}", f"{cleaning_report['after_nulls'] - cleaning_report['before_nulls']:+,}")
    b3.metric("Blank Strings", f"{cleaning_report['after_blanks']:,}", f"{cleaning_report['after_blanks'] - cleaning_report['before_blanks']:+,}")
    b4.metric("Duplicates", f"{cleaning_report['after_duplicates']:,}", f"{cleaning_report['after_duplicates'] - cleaning_report['before_duplicates']:+,}")

    for action in cleaning_report["actions_taken"]:
        st.markdown(f"- {action}")

    with st.expander("Preview Cleaned Dataset", expanded=False):
        st.dataframe(cleaned_df.head(50), width="stretch")

    # 4. Feature Engineering
    st.markdown("---")
    st.subheader("4. Feature Engineering (Zero Target Leakage)")
    with st.expander("View Engineered Features & Business Rationale", expanded=False):
        st.dataframe(get_feature_engineering_docs(), width="stretch")

    if st.button("Apply Domain Feature Engineering", type="secondary"):
        eng_df, created_feats = engineer_features(cleaned_df)
        st.session_state["engineered_df"] = eng_df
        st.session_state["engineered_features_list"] = created_feats
        st.success(f"Generated {len(created_feats)} engineered feature(s): {', '.join(created_feats)}")

    export_df = st.session_state.get("engineered_df")
    if export_df is None:
        export_df = cleaned_df
    else:
        num_e, cat_e = infer_feature_types(
            export_df, target_col=st.session_state["target_col"], id_col=st.session_state["id_col"]
        )
        st.info(
            f"Final modeling dataset ready: **{len(export_df):,} rows × {len(export_df.columns)} columns** "
            f"({len(num_e)} numerical features, {len(cat_e)} categorical features)."
        )
        with st.expander("Preview Final Feature Dataset", expanded=True):
            st.dataframe(export_df.head(50), width="stretch")

    # 5. Export Cleaned / Engineered Dataset
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Cleaned Dataset (CSV)",
            data=dataframe_to_csv_bytes(export_df),
            file_name="cleaned_customer_churn_dataset.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download Cleaned Dataset (Excel)",
            data=dataframe_to_excel_bytes(export_df, sheet_name="Cleaned_Data"),
            file_name="cleaned_customer_churn_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
