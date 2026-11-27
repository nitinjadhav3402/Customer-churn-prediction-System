"""Page 11: Prediction History — MySQL Audit Trail & Session Prediction Logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.database import test_connection
from src.database_operations import (
    delete_customer_record,
    fetch_customers,
    fetch_prediction_history,
    fetch_prediction_results,
    upsert_customer_record,
)
from src.prediction import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from src.ui_helpers import render_page_header

render_page_header(
    "Prediction History & Database Records",
    "Browse stored prediction batches, filter customer-level risk results, and manage MySQL records.",
)

db_ok, db_msg = test_connection()

tab_db_hist, tab_db_cust, tab_session = st.tabs(
    ["MySQL Prediction History", "MySQL Customer Records", "Current Session History"]
)

with tab_db_hist:
    if not db_ok:
        st.warning(db_msg)
        st.info(
            "To enable persistent MySQL history, configure `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, "
            "`MYSQL_PASSWORD`, and `MYSQL_DATABASE` in `.env` and test the connection in **Settings**."
        )
    else:
        ok_h, msg_h, hist_df = fetch_prediction_history(limit=100)
        if ok_h and not hist_df.empty:
            st.subheader("Prediction Batches")
            st.dataframe(hist_df, width="stretch")

            f1, f2, f3 = st.columns(3)
            with f1:
                batch_opts = ["All Batches"] + hist_df["id"].astype(str).tolist()
                sel_batch = st.selectbox("Filter by History ID", batch_opts)
            with f2:
                risk_sel = st.selectbox("Filter by Risk Category", ["All", "High Risk", "Medium Risk", "Low Risk"])
            with f3:
                cust_search = st.text_input("Search Customer Code", "")

            h_id = None if sel_batch == "All Batches" else int(sel_batch)
            ok_r, msg_r, res_df = fetch_prediction_results(
                history_id=h_id,
                risk_filter=risk_sel,
                search_customer=cust_search,
                limit=500,
            )
            if ok_r and not res_df.empty:
                st.subheader("Customer Prediction Details")
                st.dataframe(res_df, width="stretch")
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "Export History Results (CSV)",
                        data=dataframe_to_csv_bytes(res_df),
                        file_name="mysql_prediction_history.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                with d2:
                    st.download_button(
                        "Export History Results (Excel)",
                        data=dataframe_to_excel_bytes(res_df, sheet_name="Prediction_History"),
                        file_name="mysql_prediction_history.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        width="stretch",
                    )
            else:
                st.info("No matching prediction detail rows found.")
        elif ok_h:
            st.info("Connected to MySQL, but no prediction batches have been saved yet.")
        else:
            st.error(msg_h)

with tab_db_cust:
    if not db_ok:
        st.warning("MySQL is not connected. Configure credentials in `.env` or **Settings**.")
    else:
        with st.expander("Add or Update Customer Record", expanded=False):
            with st.form("customer_crud_form"):
                cc1, cc2, cc3 = st.columns(3)
                with cc1:
                    c_code = st.text_input("Customer Code *", placeholder="e.g., CUST-1001")
                    c_gender = st.selectbox("Gender", ["Female", "Male"])
                    c_senior = st.selectbox("Senior Citizen", [0, 1])
                    c_tenure = st.number_input("Tenure (Months)", 0, 120, 12)
                with cc2:
                    c_contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                    c_internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                    c_payment = st.selectbox(
                        "Payment Method",
                        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    )
                with cc3:
                    c_monthly = st.number_input("Monthly Charges ($)", 0.0, 1000.0, 70.0)
                    c_total = st.number_input("Total Charges ($)", 0.0, 100000.0, 840.0)
                    c_churn = st.selectbox("Actual Churn (Optional)", ["", "No", "Yes"])

                if st.form_submit_button("Save / Update Customer", type="primary"):
                    if not c_code.strip():
                        st.error("Customer Code is required.")
                    else:
                        u_ok, u_msg, _ = upsert_customer_record(
                            {
                                "customerID": c_code.strip(),
                                "gender": c_gender,
                                "SeniorCitizen": c_senior,
                                "tenure": c_tenure,
                                "Contract": c_contract,
                                "InternetService": c_internet,
                                "PaymentMethod": c_payment,
                                "MonthlyCharges": c_monthly,
                                "TotalCharges": c_total,
                                "Churn": c_churn or None,
                            }
                        )
                        if u_ok:
                            st.success(u_msg)
                            st.rerun()
                        else:
                            st.error(u_msg)

        ok_c, msg_c, cust_df = fetch_customers(limit=250)
        if ok_c and not cust_df.empty:
            st.dataframe(cust_df, width="stretch")
            del_code = st.text_input("Delete Customer by Code", placeholder="e.g., CUST-123456")
            if st.button("Delete Customer Record"):
                if del_code.strip():
                    d_ok, d_msg = delete_customer_record(del_code.strip())
                    if d_ok:
                        st.success(d_msg)
                        st.rerun()
                    else:
                        st.error(d_msg)
        elif ok_c:
            st.info("No customer records saved in MySQL yet.")
        else:
            st.error(msg_c)

with tab_session:
    local_hist = st.session_state.get("local_prediction_history", [])
    if local_hist:
        local_df = pd.DataFrame(local_hist)
        st.dataframe(local_df, width="stretch")
        st.download_button(
            "Download Session History (CSV)",
            data=dataframe_to_csv_bytes(local_df),
            file_name="session_prediction_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No individual predictions recorded in this browser session yet.")
