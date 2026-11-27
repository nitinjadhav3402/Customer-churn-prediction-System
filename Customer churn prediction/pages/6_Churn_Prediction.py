"""Page 6: Customer Churn Prediction — Individual & Bulk Prediction Workflows."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid

import importlib
import streamlit as st

import src.ui_helpers as ui_helpers
from config.database import test_connection
from src.data_cleaning import DataValidationError, clean_dataset, validate_and_load_file
from src.data_processing import generate_sample_telco_dataset
from src.database_operations import save_bulk_predictions_to_db, save_individual_prediction_to_db
from src.explainability import plot_individual_shap_contributions
from src.feature_engineering import engineer_features
from src.model_training import load_model_bundle, save_model_bundle, train_and_evaluate_models
from src.prediction import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    predict_bulk_customers,
    predict_single_customer,
)
from src.risk_classification import summarize_risk_distribution
from src.ui_helpers import (
    get_active_dataset,
    get_active_model_bundle,
    render_kpi_card,
    render_page_header,
    render_risk_badge,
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
    "Customer Churn Prediction",
    "Predict individual customer churn or score bulk CSV/Excel files without requiring target labels.",
)

bundle = get_active_model_bundle()
if bundle is None:
    st.warning("No active trained model found. Train and save a model in **Model Training**, or train a starter demo model below.")
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        safe_page_link("pages/4_Model_Training.py", label="Go to Model Training", icon=":material/model_training:")
    with c_btn2:
        if st.button("Quick Train & Activate Starter Demo Model", type="primary"):
            with st.spinner("Training starter model on synthetic Telco demonstration dataset..."):
                demo_df = generate_sample_telco_dataset(n_rows=1200, random_state=42)
                cleaned_demo, _ = clean_dataset(demo_df, target_col="Churn", id_col="customerID")
                eng_demo, _ = engineer_features(cleaned_demo)
                sess = train_and_evaluate_models(
                    df=eng_demo,
                    selected_algorithms=["Logistic Regression", "Random Forest", "XGBoost"],
                    target_col="Churn",
                    id_col="customerID",
                    test_size=0.20,
                    cv_folds=5,
                    imbalance_strategy="class_weight",
                )
                sess["is_sample_demo"] = True
                path, _ = save_model_bundle(sess)
                st.session_state["active_model_bundle"] = load_model_bundle(path)
                st.session_state["training_session"] = sess
                st.success(f"Trained & activated {sess['best_model_name']} ({sess['model_version']}).")
                st.rerun()
    st.stop()

if bundle.get("is_sample_demo"):
    st.info(
        "Currently using a **Starter Model trained on Synthetic Demo Data**. "
        "For real business predictions, upload your dataset in **Data Management** and retrain in **Model Training**."
    )

st.caption(
    f"Active Model: **{bundle.get('model_name')}** (`{bundle.get('model_version')}`) · "
    f"Risk Thresholds: Low < {st.session_state['low_risk_max']*100:.0f}% · "
    f"High >= {st.session_state['high_risk_min']*100:.0f}%"
)

tab_ind, tab_bulk = st.tabs(["Individual Customer Prediction", "Bulk Customer Prediction (CSV / Excel)"])

with tab_ind:
    with st.form("individual_prediction_form"):
        st.subheader("Enter Customer Profile")
        c1, c2, c3 = st.columns(3)

        with c1:
            customer_id = st.text_input("Customer ID (optional)", value=f"CUST-{uuid.uuid4().hex[:6].upper()}")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=6, step=1)

        with c2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        with c3:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        m1, m2 = st.columns(2)
        with m1:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=1000.0, value=84.50, step=1.0)
        with m2:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=float(round(monthly_charges * max(tenure, 1), 2)),
                step=10.0,
            )

        submitted = st.form_submit_button("Predict Customer Churn", type="primary", width="stretch")

    if submitted:
        customer_payload = {
            "customerID": customer_id.strip() or "CUST-SINGLE",
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }

        try:
            with st.spinner("Running prediction & SHAP attribution..."):
                pred_res = predict_single_customer(
                    customer_data=customer_payload,
                    bundle=bundle,
                    low_risk_max=st.session_state["low_risk_max"],
                    high_risk_min=st.session_state["high_risk_min"],
                    retention_config=st.session_state["retention_config"],
                    include_shap=True,
                )
            st.session_state["last_individual_prediction"] = {
                "customer": customer_payload,
                "result": pred_res,
            }
            st.session_state["local_prediction_history"].insert(
                0,
                {
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "mode": "individual",
                    "customer_code": customer_payload["customerID"],
                    "predicted_label": pred_res["predicted_label"],
                    "churn_probability": pred_res["churn_probability"],
                    "risk_category": pred_res["risk_category"],
                    "recommended_action": pred_res["recommendation"]["recommended_action"],
                    "model_version": pred_res["model_version"],
                },
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    last_ind = st.session_state.get("last_individual_prediction")
    if last_ind:
        res = last_ind["result"]
        cust = last_ind["customer"]
        st.markdown("---")
        st.subheader(f"Prediction Result — {cust['customerID']}")

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card(
                "Churn Prediction",
                res["predicted_label"],
                "Model binary classification",
                "red" if res["predicted_label"] == "Yes" else "green",
            )
        with k2:
            render_kpi_card(
                "Churn Probability",
                f"{res['churn_probability_pct']:.1f}%",
                f"Model: {res['model_name']}",
                "purple",
            )
        with k3:
            st.markdown('<div class="kpi-card kpi-accent-amber">', unsafe_allow_html=True)
            st.markdown('<div class="kpi-label">Risk Category</div>', unsafe_allow_html=True)
            st.markdown(render_risk_badge(res["risk_category"]), unsafe_allow_html=True)
            st.markdown(
                f'<div class="kpi-delta">Priority: {res["recommendation"]["priority"]}</div></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        rec = res["recommendation"]
        st.markdown(
            f"""
            <div class="section-card">
                <strong>Retention Strategy:</strong> {rec['strategy']} (Priority: <strong>{rec['priority']}</strong>)<br>
                <strong>Recommended Action:</strong> {rec['recommended_action']}<br>
                <strong>Reasoning:</strong> {rec['explanation']}<br>
                <span style="color:#64748B; font-size:0.85rem;">{rec['estimated_opportunity']} — {rec['disclaimer']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if res.get("shap_details"):
            shap_det = res["shap_details"]
            st.markdown(f"**Top Churn Factors ({shap_det['explainer_type']}):** {shap_det['summary_text']}")
            st.plotly_chart(
                plot_individual_shap_contributions(shap_det["contributions_df"]),
                width="stretch",
            )
        elif res.get("shap_error"):
            st.info(f"SHAP explanation notice: {res['shap_error']}")

        db_ok, db_msg = test_connection()
        if db_ok:
            if st.button("Save Individual Prediction to MySQL", width="content"):
                ok_save, save_msg = save_individual_prediction_to_db(cust, res, bundle)
                if ok_save:
                    st.success(save_msg)
                else:
                    st.error(save_msg)
        else:
            st.info("MySQL is not configured/connected — prediction is stored in session history. Configure MySQL in **Settings** to persist to database.")

with tab_bulk:
    st.subheader("Bulk Customer Scoring")
    st.caption(
        "Upload a CSV or Excel file containing customer attributes. The target `Churn` column is **not** required."
    )

    b_col1, b_col2 = st.columns([2.2, 1])
    with b_col1:
        bulk_file = st.file_uploader(
            "Upload CSV/Excel for Bulk Prediction",
            type=["csv", "xlsx", "xls"],
            key="bulk_pred_uploader",
        )
    with b_col2:
        active_df = get_active_dataset()
        st.markdown("**Or score active workspace dataset**")
        if active_df is not None:
            if st.button("Score Current Loaded Dataset", width="stretch"):
                try:
                    with st.spinner("Scoring active dataset..."):
                        scored = predict_bulk_customers(
                            active_df,
                            bundle=bundle,
                            low_risk_max=st.session_state["low_risk_max"],
                            high_risk_min=st.session_state["high_risk_min"],
                            retention_config=st.session_state["retention_config"],
                        )
                    st.session_state["bulk_prediction_df"] = scored
                    st.session_state["_bulk_source_name"] = st.session_state.get("dataset_meta", {}).get("filename", "workspace_dataset")
                    st.success(f"Scored {len(scored):,} customers successfully!")
                except Exception as exc:
                    st.error(f"Bulk prediction error: {exc}")
        else:
            st.caption("No active dataset loaded.")

    if bulk_file is not None:
        if st.button("Run Bulk Prediction on Uploaded File", type="primary"):
            try:
                bulk_df, bulk_meta = validate_and_load_file(bulk_file)
                with st.spinner(f"Scoring {len(bulk_df):,} customer records..."):
                    scored = predict_bulk_customers(
                        bulk_df,
                        bundle=bundle,
                        low_risk_max=st.session_state["low_risk_max"],
                        high_risk_min=st.session_state["high_risk_min"],
                        retention_config=st.session_state["retention_config"],
                    )
                st.session_state["bulk_prediction_df"] = scored
                st.session_state["_bulk_source_name"] = bulk_meta["filename"]
                st.success(f"Scored {len(scored):,} customers from `{bulk_meta['filename']}`!")
            except (DataValidationError, ValueError) as exc:
                st.error(f"Bulk file validation error: {exc}")
            except Exception as exc:
                st.error(f"Bulk prediction failed: {exc}")

    scored_df = st.session_state.get("bulk_prediction_df")
    if scored_df is not None and not scored_df.empty:
        st.markdown("---")
        risk_sum = summarize_risk_distribution(scored_df)
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_kpi_card("Scored Customers", f"{risk_sum['total']:,}", f"Avg Prob: {risk_sum['avg_probability']*100:.1f}%", "blue")
        with s2:
            render_kpi_card("High Risk", f"{risk_sum['high_count']:,}", f"{risk_sum['high_pct']}% of batch", "red")
        with s3:
            render_kpi_card("Medium Risk", f"{risk_sum['medium_count']:,}", f"{risk_sum['medium_pct']}% of batch", "amber")
        with s4:
            render_kpi_card("Low Risk", f"{risk_sum['low_count']:,}", f"{risk_sum['low_pct']}% of batch", "green")

        f_col1, f_col2 = st.columns([1, 2])
        with f_col1:
            risk_filter = st.multiselect(
                "Filter by Risk Category",
                options=["High Risk", "Medium Risk", "Low Risk"],
                default=["High Risk", "Medium Risk", "Low Risk"],
            )
        with f_col2:
            search_q = st.text_input("Search Customer ID / Attribute", placeholder="e.g., DEMO-10005 or Fiber")

        view_df = scored_df[scored_df["risk_category"].isin(risk_filter)] if risk_filter else scored_df
        if search_q.strip():
            mask = view_df.astype(str).apply(lambda col: col.str.contains(search_q.strip(), case=False, na=False)).any(axis=1)
            view_df = view_df[mask]

        st.dataframe(view_df, width="stretch")

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download Predictions (CSV)",
                data=dataframe_to_csv_bytes(view_df),
                file_name="churn_predictions.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Download Predictions (Excel)",
                data=dataframe_to_excel_bytes(view_df, sheet_name="Predictions"),
                file_name="churn_predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        with dl3:
            if st.button("Save Batch to MySQL", width="stretch"):
                ok_db, msg_db = save_bulk_predictions_to_db(
                    scored_df,
                    bundle=bundle,
                    source_filename=st.session_state.get("_bulk_source_name", "bulk_upload.csv"),
                )
                if ok_db:
                    st.success(msg_db)
                else:
                    st.warning(msg_db)
