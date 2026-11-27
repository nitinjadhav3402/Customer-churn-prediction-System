# Technical Project Documentation — Customer Churn Prediction & Retention Analytics System

## 1. Architectural Overview
The application follows a layered, modular Python architecture that separates configuration, data engineering, ML modeling, explainability, business rules, database persistence, and Streamlit presentation:

- **`config/`**: Environment loading (`python-dotenv`), logging, default risk thresholds, and MySQL SQLAlchemy engine configuration (`config/config.py`, `config/database.py`).
- **`src/`**: Stateless, testable domain modules:
  - `data_cleaning.py`: File validation, encoding fallback (`utf-8` / `latin-1`), schema auditing, numeric-string coercion, duplicate handling, missing-value imputation, and IQR outlier inspection.
  - `feature_engineering.py`: Leak-free domain feature creation (`tenure_group`, `monthly_charge_category`, `total_charges_per_tenure`, `charge_growth_ratio`, `contract_duration_months`, `service_subscription_count`, `payment_type_category`, `customer_value_segment`).
  - `data_processing.py`: Automatic feature-type inference and `ColumnTransformer` construction (`SimpleImputer` + `StandardScaler`, `SimpleImputer` + `OneHotEncoder`).
  - `eda.py`: Customer, churn, and financial KPIs plus interactive Plotly charts.
  - `model_training.py`: Stratified train-test splitting, Stratified K-Fold CV, `class_weight` / in-pipeline `SMOTE`, `RandomizedSearchCV` hyperparameter tuning, 6-model benchmarking, and `joblib` bundle persistence.
  - `model_evaluation.py`: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Confusion Matrix, Classification Report, and ROC/PR curve visualization.
  - `risk_classification.py`: Configurable Low / Medium / High risk tier mapping and distribution summaries.
  - `explainability.py`: SHAP TreeExplainer, LinearExplainer, and KernelExplainer integration with encoded-to-original feature aggregation.
  - `recommendation_engine.py`: Rule-based retention strategy engine combining risk tier with contract, tenure, MRR, payment, and add-on attributes.
  - `prediction.py`: Unified single-customer and bulk scoring pipeline ensuring identical cleaning and feature engineering at inference time.
  - `database_operations.py`: SQLAlchemy ORM models and parameterized CRUD / batch persistence functions.
  - `ui_helpers.py`: Shared Streamlit session state, CSS loader, KPI cards, and Power BI CSV export generator.
- **`pages/`**: Twelve focused Streamlit UI pages orchestrated via `st.navigation` in `app.py`.

---

## 2. Preventing Data Leakage (End-to-End Guarantees)
1. **Feature Engineering:** All engineered features use only non-target predictor columns. `customer_value_segment` uses fixed domain cutoffs (`tenure >= 24`, `MonthlyCharges >= 65.0`) rather than target labels.
2. **Train-Test Separation:** `train_test_split(..., stratify=y)` executes *before* fitting any imputer, scaler, encoder, or SMOTE sampler.
3. **In-Pipeline Preprocessing & Resampling:** `ColumnTransformer` and optional `SMOTE` (via `imblearn.pipeline.Pipeline`) sit inside the Scikit-learn pipeline so cross-validation and `RandomizedSearchCV` fit transformations strictly on training folds.
4. **Inference Parity:** `prepare_prediction_features()` applies the exact deterministic cleaning and `engineer_features()` transformations on new individual or bulk inputs before passing them to `pipeline.predict_proba()`.

---

## 3. Model Selection & Imbalance Strategy
Customer churn datasets are typically imbalanced (~20–30% churners). Choosing a model by **Accuracy** alone rewards predicting the majority class (`No`). Therefore:
- Every model is evaluated on the same untouched stratified test set.
- Cross-validation optimizes **F1-score**.
- Final model selection defaults to a weighted **Composite Score**:
  $$\text{Composite} = 0.40 \times \text{F1} + 0.35 \times \text{Recall} + 0.25 \times \text{ROC-AUC}$$
  Users can also switch selection to `F1-Score`, `Recall`, `ROC-AUC`, or `PR-AUC`.

---

## 4. Model Artifact Bundle Specification
Saved `.joblib` files in `models/` store a dictionary containing:
- `pipeline`: Complete fitted preprocessing + classifier pipeline.
- `model_version`, `model_name`, `algorithm`, `trained_at`, `imbalance_strategy`.
- `feature_columns`, `numeric_features`, `categorical_features`, `target_col`.
- `metrics`, `cv_score`, `best_params`, `config`.
- `background_sample`: Compact training-set sample (up to 250 rows) used as the SHAP reference background distribution.

A lightweight JSON metadata sidecar and `models/active_model.json` pointer allow quick inspection and automatic loading on app startup.

---

## 5. Database Schema & Security Design
- Credentials are read strictly from environment variables via `config/database.py` (`.env` is gitignored).
- All database reads and writes use SQLAlchemy ORM parameterized queries.
- Foreign keys connect `prediction_results.history_id -> prediction_history.id`, `prediction_results.customer_id -> customers.id`, and `prediction_history.model_version -> model_info.model_version`.
- If MySQL is not configured or unreachable, the UI surfaces clear setup instructions and keeps session history functional without pretending records were saved.

---

## 6. Error Handling & Edge Cases
- **Upload Validation:** Enforces extension whitelist (`.csv`, `.xlsx`, `.xls`), file size cap (`MAX_UPLOAD_MB`), empty file rejection, and UTF-8/Latin-1 decoding fallback.
- **Telco Formatting Quirks:** Blank whitespace strings in `TotalCharges` (common when `tenure == 0`) are converted to `NaN` and imputed cleanly instead of crashing numeric casting or dropping customers.
- **Optional Dependencies:** Missing `xgboost`, `imbalanced-learn`, or `shap` packages are detected at import time and handled gracefully with clear UI notices.
- **Missing Target Column in Prediction:** Bulk scoring explicitly permits CSV/Excel files without a `Churn` column.
