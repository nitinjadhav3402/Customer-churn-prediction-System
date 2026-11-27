# Power BI Integration Guide

> **Transparency Note:** This repository provides Power BI–ready CSV exports and a normalized MySQL schema so you can build an interactive Power BI Desktop report. No `.pbix` binary file is bundled; instead, follow the steps below to connect your exported data or live MySQL database to Power BI.

---

## Option A: Connect Using Exported CSV Files (Fastest)

1. Run the Streamlit app (`streamlit run app.py`).
2. Upload & clean your dataset in **Data Management** (and optionally apply feature engineering).
3. Train/load a model and run **Bulk Prediction** in **Customer Churn Prediction**.
4. Open **Business Analytics** and click **Export All Power BI Datasets to `exports/`**.
5. This generates up to five clean CSV files in `exports/`:
   - `powerbi_clean_customers.csv` — Cleaned & engineered customer attributes.
   - `powerbi_prediction_results.csv` — Scored customers with `predicted_label`, `churn_probability`, `risk_category`, `retention_priority`, and `recommended_action`.
   - `powerbi_churn_risk_analysis.csv` — Aggregated counts, average probability, and spend by risk tier, contract, and payment method.
   - `powerbi_customer_segmentation.csv` — Segment-level customer counts and monthly/historical revenue.
   - `powerbi_model_performance.csv` — Model evaluation comparison metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC).
6. In **Power BI Desktop**:
   - Click **Home → Get Data → Text/CSV**.
   - Load `powerbi_prediction_results.csv` and `powerbi_model_performance.csv` (and `powerbi_clean_customers.csv` if separate).
   - Verify data types in **Power Query Editor** (`churn_probability` as Decimal Number, `MonthlyCharges` as Currency/Decimal, `tenure` as Whole Number).

---

## Option B: Connect Directly to MySQL Database

1. Ensure MySQL is running and `database/schema.sql` has been executed.
2. Save customers and predictions from the Streamlit app to MySQL.
3. In **Power BI Desktop**:
   - Click **Home → Get Data → Database → MySQL database**.
   - Enter Server (`localhost` or cloud host) and Database (`customer_churn_db`).
   - Select tables: `customers`, `prediction_history`, `prediction_results`, `model_info`.
   - In **Model View**, verify relationships:
     - `prediction_history[id]` (1) → `prediction_results[history_id]` (*)
     - `customers[id]` (1) → `prediction_results[customer_id]` (*)
     - `model_info[model_version]` (1) → `prediction_history[model_version]` (*)

---

## Recommended Power BI KPI Cards & DAX Measures

Create a dedicated `_Measures` table in Power BI with these DAX measures:

```dax
Total Customers = COUNTROWS(powerbi_prediction_results)

High Risk Customers =
CALCULATE(
    COUNTROWS(powerbi_prediction_results),
    powerbi_prediction_results[risk_category] = "High Risk"
)

High Risk % =
DIVIDE([High Risk Customers], [Total Customers], 0)

Avg Churn Probability =
AVERAGE(powerbi_prediction_results[churn_probability])

Observed Monthly Revenue =
SUM(powerbi_prediction_results[MonthlyCharges])

Prob Weighted MRR at Risk =
SUMX(
    powerbi_prediction_results,
    powerbi_prediction_results[MonthlyCharges] * powerbi_prediction_results[churn_probability]
)
```

---

## Recommended Report Pages & Visuals

1. **Executive Churn Overview**
   - **KPI Cards:** Total Customers, High Risk Customers, High Risk %, Avg Churn Probability, Observed Monthly Revenue, Prob-Weighted MRR at Risk.
   - **Donut Chart:** Customer Count by `risk_category` (`High Risk`, `Medium Risk`, `Low Risk`).
   - **Clustered Bar Chart:** Average Churn Probability by `Contract` and `InternetService`.
   - **Slicers:** `Contract`, `PaymentMethod`, `tenure_group`, `risk_category`.

2. **Retention Action & Revenue Protection**
   - **Matrix / Table:** Customer ID, `Contract`, `MonthlyCharges`, `churn_probability`, `retention_priority`, `recommended_action` (filtered to `High Risk` & `Critical` priority).
   - **Stacked Column Chart:** Monthly Revenue by `customer_value_segment` and `risk_category`.

3. **Model Governance View**
   - **Clustered Column Chart:** `powerbi_model_performance` comparing `F1-Score`, `Recall`, `Precision`, and `ROC-AUC` across trained algorithms.
