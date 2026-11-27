# Customer Churn Prediction & Retention Analytics System (ChurnIQ)

## 1. Project Title
**Customer Churn Prediction & Retention Analytics System**

## 2. Project Overview
ChurnIQ is an end-to-end, production-structured Data Science, Machine Learning, Explainable AI (XAI), and Business Intelligence platform built with Python and Streamlit. It enables subscription and telecom organizations to ingest customer datasets, audit and clean data transparently, perform interactive exploratory analysis, train and benchmark six machine learning models without data leakage, explain individual and global predictions with SHAP, generate rule-based retention action plans, persist prediction history in MySQL, and export clean analytical tables for Power BI.

## 3. Problem Statement
Acquiring a new customer is significantly more expensive than retaining an existing subscriber. Telecom and SaaS businesses face recurring revenue erosion when high-value customers cancel due to flexible month-to-month contracts, billing friction, price sensitivity, or lack of sticky support/security services. Without proactive risk scoring and transparent explanation of churn drivers, retention teams cannot prioritize outreach effectively.

## 4. Project Objectives
- Build an automated, leak-free ML pipeline for tabular churn datasets (supporting the IBM Telco Customer Churn schema and custom CSV/Excel uploads).
- Compare multiple classification algorithms using business-relevant metrics (F1-Score, Recall, ROC-AUC, PR-AUC) rather than accuracy alone.
- Provide global and customer-level Explainable AI (SHAP) insights in plain business language.
- Translate predicted churn probabilities into configurable Low, Medium, and High risk tiers and transparent rule-based retention playbooks.
- Persist customers, model metadata, and prediction history in MySQL using parameterized SQLAlchemy ORM queries.
- Export clean datasets compatible with Power BI dashboards and support cloud deployment.

## 5. Key Features
- **12-Page Enterprise Streamlit Dashboard:** Clean light-themed SaaS UI with interactive Plotly charts, KPI cards, filtering, and search.
- **Data Management Module:** CSV/Excel upload validation, automatic target/ID detection, before-and-after cleaning audit, blank numeric string coercion (`TotalCharges`), IQR outlier analysis, duplicate removal, and zero-leakage feature engineering.
- **Multi-Model Training & Comparison:** Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, and XGBoost with Stratified Train-Test Split, Stratified K-Fold CV, `class_weight` or in-pipeline `SMOTE`, and optional `RandomizedSearchCV` tuning.
- **Individual & Bulk Predictions:** Score single customer profiles or batch CSV/Excel files (without requiring the target column) and download results in CSV/Excel.
- **Explainable AI (SHAP):** TreeExplainer, LinearExplainer, and KernelExplainer support with global importance bars, beeswarm summary plots, and individual positive/negative driver breakdowns.
- **Rule-Based Retention Engine:** Configurable discount caps and MRR thresholds generating prioritized retention actions with clear heuristic disclaimers.
- **MySQL Integration & Power BI Exports:** Normalized 4-table MySQL schema (`customers`, `model_info`, `prediction_history`, `prediction_results`) and one-click Power BI CSV exports.

## 6. Technology Stack
- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost, imbalanced-learn (SMOTE), joblib
- **Explainable AI:** SHAP
- **Database:** MySQL, SQLAlchemy, PyMySQL, python-dotenv
- **Web Application:** Streamlit
- **BI & Testing:** Power BI (CSV/MySQL integration), pytest, openpyxl

## 7. System Architecture
```
[CSV / Excel Upload]
        │
        ▼
[Data Cleaning & Audit (src/data_cleaning.py)] ──► Preserves raw_df
        │
        ▼
[Feature Engineering (src/feature_engineering.py)] ──► Zero target leakage
        │
        ▼
[Stratified Split + ColumnTransformer + SMOTE/ClassWeight + 6 Models (src/model_training.py)]
        │
        ├──► [Model Evaluation & Curves (src/model_evaluation.py)]
        ├──► [Saved Joblib Bundle (models/)]
        │
        ▼
[Individual / Bulk Prediction (src/prediction.py)]
        │
        ├──► [Risk Tiers (src/risk_classification.py)]
        ├──► [SHAP Explanations (src/explainability.py)]
        ├──► [Retention Playbooks (src/recommendation_engine.py)]
        ├──► [MySQL Persistence (src/database_operations.py)]
        └──► [Power BI CSV Exports (exports/)]
```

## 8. Project Folder Structure
```text
Customer churn prediction/
├── app.py
├── config/
│   ├── config.py
│   └── database.py
├── pages/
│   ├── 1_Home_Dashboard.py
│   ├── 2_Data_Management.py
│   ├── 3_Exploratory_Data_Analysis.py
│   ├── 4_Model_Training.py
│   ├── 5_Model_Performance.py
│   ├── 6_Churn_Prediction.py
│   ├── 7_Risk_Analysis.py
│   ├── 8_Explainable_AI.py
│   ├── 9_Retention_Recommendations.py
│   ├── 10_Business_Analytics.py
│   ├── 11_Prediction_History.py
│   └── 12_Settings.py
├── src/
│   ├── data_cleaning.py
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── eda.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── prediction.py
│   ├── risk_classification.py
│   ├── explainability.py
│   ├── recommendation_engine.py
│   ├── database_operations.py
│   └── ui_helpers.py
├── database/
│   └── schema.sql
├── models/
├── exports/
├── reports/
├── assets/
│   └── style.css
├── tests/
│   ├── test_data_processing.py
│   ├── test_prediction.py
│   └── test_recommendations.py
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── POWER_BI_GUIDE.md
├── PROJECT_DOCUMENTATION.md
└── INTERVIEW_PREPARATION.md
```

## 9. Dataset Information
The platform is designed around the **IBM Telco Customer Churn Dataset** schema (21 columns: `customerID`, demographics, service subscriptions, contract/billing details, `MonthlyCharges`, `TotalCharges`, and `Churn`), while supporting any clean tabular churn CSV/Excel dataset.
- **Recommended Source:** Search *"IBM Telco Customer Churn dataset"* on Kaggle or IBM Community Data Assets and download `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- **Upload Workflow:** Open **Data Management** → upload your `.csv` or `.xlsx` file manually. For quick offline testing, you can also click **Load Sample Demo Dataset**, which generates clearly labeled synthetic Telco-schema data.

## 10. Data Preprocessing
- Whitespace trimming and blank string (`" "`) conversion to `NaN` (handles Telco `TotalCharges` blank rows for `tenure == 0`).
- Safe numeric type coercion and explicit missing-value imputation (`median`/`mean`/`zero` for numeric, `mode` for categorical).
- Exact duplicate removal and IQR outlier inspection (without silently deleting valid records).
- `ColumnTransformer` + `Pipeline` (`SimpleImputer` + `StandardScaler` for numericals; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categoricals) fitted strictly on training folds.

## 11. Exploratory Data Analysis
Interactive Plotly charts cover customer demographics (`gender`, `SeniorCitizen`, `Dependents`), churn rates by `Contract`, `PaymentMethod`, `InternetService`, and `tenure_group`, observed revenue comparisons, distributions, box plots, scatter plots, and correlation heatmaps with live filtering.

## 12. Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors
5. Support Vector Machine (RBF with probability calibration)
6. XGBoost Classifier

## 13. Model Evaluation
Models are evaluated on an untouched stratified test split across **Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, Confusion Matrix, Classification Report, ROC Curve, and Precision-Recall Curve. Model selection defaults to a **Composite Score** (`0.40 * F1 + 0.35 * Recall + 0.25 * ROC-AUC`) so imbalanced churners are not overlooked.

## 14. Explainable AI
Integrated SHAP explanations compute global feature importance (both encoded and aggregated back to original customer attributes), beeswarm summary plots, and per-customer directional contributions (factors increasing vs. decreasing churn probability), explicitly noting that statistical feature attribution does not prove causation.

## 15. Customer Retention System
Assigns risk tiers using configurable probability thresholds (defaults: **Low < 30%**, **Medium 30%–<70%**, **High >= 70%**) and generates prioritized retention actions (`Critical`, `High`, `Medium`, `Low`) from observed customer attributes without fabricating complaints or satisfaction scores.

## 16. Database Design
`database/schema.sql` defines four indexed InnoDB tables: `customers`, `model_info`, `prediction_history`, and `prediction_results` with foreign keys and parameterized SQLAlchemy ORM queries. When MySQL is unconfigured, the app stays functional and shows clear setup instructions rather than faking database writes.

## 17. Installation Instructions
```bash
git clone <your-repo-url>
cd "Customer churn prediction"
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and enter your MySQL credentials if using database persistence:
```bash
copy .env.example .env
```

## 18. How to Run the Project
```bash
streamlit run app.py
```
Run automated tests:
```bash
pytest -v
```

## 19. Screenshots Section
After launching `streamlit run app.py`, you can capture and add screenshots of the following screens to `reports/` and reference them here:
- *Home Dashboard & KPI Overview*
- *Data Management Cleaning Audit*
- *Model Training & Performance Comparison*
- *Customer Churn Prediction & SHAP Waterfall*
- *Business Analytics & Power BI Export*

## 20. Future Improvements
- Probability calibration curves (Platt scaling / Isotonic regression) and cost-sensitive decision threshold optimization.
- Automated drift detection (PSI / KS-test) between training baseline and incoming bulk batches.
- FastAPI inference microservice alongside the Streamlit analytics UI.
- Direct uplift modeling (A/B tested retention offer response modeling) once historical campaign outcomes are available.

---

## Deploying to Streamlit Community Cloud
1. Push this repository to GitHub (`.gitignore` excludes `.env`, `models/*.joblib`, `exports/*.csv`, and `.venv/`).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Add database secrets in **App Settings → Secrets** (or environment variables) matching `.env.example`, pointing to an externally hosted MySQL instance (e.g., AWS RDS, Azure Database for MySQL, Aiven, or Railway) since `localhost` is not reachable from cloud containers.
4. Click **Deploy**.
