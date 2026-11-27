# Interview Preparation Guide — Customer Churn Prediction & Retention Analytics System

## 1. 60-Second Project Introduction (Elevator Pitch)
> "I built an end-to-end **Customer Churn Prediction & Retention Analytics System** using Python, Scikit-learn, XGBoost, SHAP, Streamlit, MySQL, and Power BI exports. Unlike a simple notebook model, it is structured as a 12-module SaaS analytics platform covering data auditing and cleaning, leak-free feature engineering, stratified training and comparison of six ML algorithms with class-imbalance handling, SHAP explainability for both global and customer-level drivers, a configurable rule-based retention engine, MySQL persistence via SQLAlchemy, and automated pytest tests."

---

## 2. Core Project Walkthrough for Interviews

- **Problem Statement:** Telecom and subscription companies lose recurring revenue when customers churn silently. Retaining an existing customer is far cheaper than acquiring a new one, so teams need accurate churn probabilities, clear explanations of *why* a customer is at risk, and actionable retention priorities.
- **Why IBM Telco Schema:** It represents real subscription business dynamics—demographics, tenure, multi-service adoption, contract terms, payment methods, and monthly vs. total billing—alongside real data quirks like whitespace strings in `TotalCharges` and class imbalance (~26–27% churn in the classic benchmark).
- **Data Cleaning:** Preserves raw uploaded data, trims whitespace, converts blank strings to `NaN`, coerces numeric-text columns (`TotalCharges`), detects duplicates and IQR outliers without silently dropping valid records, and reports before-and-after counts.
- **Feature Engineering (Zero Target Leakage):** Creates `tenure_group`, `monthly_charge_category`, `total_charges_per_tenure`, `charge_growth_ratio`, `contract_duration_months`, `service_subscription_count`, `payment_type_category`, and `customer_value_segment` strictly from predictor columns.
- **EDA Findings Typical in Telco Churn:** Month-to-month contracts, short tenure (0–12 months), electronic check billing, fiber-optic plans without tech support/security add-ons, and higher monthly charges tend to show elevated churn rates.
- **Why Multiple Algorithms:** Comparing linear (`Logistic Regression`), distance/margin (`KNN`, `SVM`), single-tree (`Decision Tree`), bagging (`Random Forest`), and gradient boosting (`XGBoost`) models shows whether non-linear interactions improve Recall/F1/ROC-AUC over an interpretable baseline.
- **Best Model Selection:** Selected using a composite of **F1-Score, Recall, and ROC-AUC** (not accuracy alone), because missing a churning customer (False Negative) costs recurring revenue.
- **How the Prediction Pipeline Works:** Single and bulk inputs pass through the same deterministic cleaning and feature engineering functions, then into the saved Scikit-learn `Pipeline` (`ColumnTransformer` + classifier), outputting probability, risk tier (`<30%` Low, `30%–<70%` Medium, `>=70%` High), SHAP factor breakdown, and rule-based retention actions.
- **MySQL Integration:** Uses SQLAlchemy + PyMySQL with environment variables (`.env`), normalized tables (`customers`, `model_info`, `prediction_history`, `prediction_results`), foreign keys, and graceful fallback messaging when unconfigured.
- **Limitations & Future Improvements:** Retention rules are business heuristics (not causal uplift models trained on A/B retention campaign outcomes); probability calibration, automated data drift monitoring, and FastAPI microservice deployment are natural next steps.

---

## 3. 32 Technical Interview Questions & Clear Answers

### Machine Learning & Churn Modeling
1. **What is customer churn prediction, and why is it treated as a binary classification problem?**
   Churn prediction estimates whether a customer will cancel or leave within a given period (`1 = Churned`, `0 = Retained`). Because the outcome has two discrete classes and we also want risk scores (`predict_proba`), it is framed as binary classification.
2. **Why is Accuracy a bad metric for churn prediction?**
   If 75% of customers stay and 25% churn, a dummy model predicting "No Churn" for everyone gets 75% accuracy while catching 0% of churners. We rely on **Recall, Precision, F1-Score, ROC-AUC, and PR-AUC** instead.
3. **Explain Precision vs. Recall in a retention campaign.**
   - **Precision:** Out of customers flagged as churners, how many actually churned. Low precision wastes retention discounts on loyal customers.
   - **Recall:** Out of all actual churners, how many the model caught. Low recall means missing customers who end up leaving.
4. **What is F1-Score, and when do you use it?**
   F1-Score is the harmonic mean of Precision and Recall: $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$. It penalizes extreme imbalance between the two and is useful when both missed churners and wasted outreach have business cost.
5. **Explain the Confusion Matrix in simple terms.**
   A 2×2 table comparing Actual vs. Predicted labels: True Positives (caught churners), False Positives (false alarms), True Negatives (correctly identified retained customers), and False Negatives (missed churners).
6. **What is ROC-AUC?**
   The ROC curve plots True Positive Rate (Recall) against False Positive Rate across all probability thresholds. ROC-AUC (0.5 to 1.0) measures how well the model ranks a random churner higher in probability than a random non-churner.
7. **When is PR-AUC (Precision-Recall AUC) preferred over ROC-AUC?**
   When the positive (churn) class is rare, ROC-AUC can look overly optimistic because True Negatives keep FPR low. PR-AUC focuses directly on minority-class Precision and Recall.
8. **How did you handle class imbalance without causing data leakage?**
   Two ways inside the pipeline: `class_weight="balanced"` (or `scale_pos_weight` in XGBoost) and **SMOTE inside `imblearn.pipeline.Pipeline`**. Placing SMOTE inside the pipeline ensures synthetic samples are generated *only* from training folds during CV and never touch validation or test data.
9. **What is target leakage, and how did you prevent it?**
   Target leakage happens when information from the target or future outcome sneaks into training features or preprocessing (like fitting `StandardScaler` on the full dataset before splitting). We prevented it by splitting first (`stratify=y`), computing all engineered features without target labels, and fitting `ColumnTransformer` strictly on `X_train`.
10. **Why did you use stratified train-test split and Stratified K-Fold CV?**
    Stratification preserves the exact churn-to-retained ratio in both train and test sets and across every CV fold, giving stable and unbiased evaluation metrics.
11. **How does Logistic Regression work for churn?**
    It computes a weighted linear combination of features and passes it through a sigmoid function to output a probability between 0 and 1. It is fast, well-calibrated, and easy to interpret via coefficients/odds ratios.
12. **What is the difference between Random Forest and XGBoost?**
    Random Forest builds many independent decision trees in parallel using bootstrap samples (bagging) to reduce variance. XGBoost builds trees sequentially (gradient boosting), where each new tree corrects the residual errors of previous trees, using regularization (`L1/L2`) to control overfitting.
13. **Why do KNN and SVM require feature scaling while Decision Trees do not?**
    KNN and RBF-SVM rely on Euclidean distances between feature vectors; large-scale features like `TotalCharges` (thousands) would dominate `tenure` (0–72) without `StandardScaler`. Decision Trees split on single-feature thresholds, which are scale-invariant.
14. **How do you prevent overfitting in tree-based models?**
    Limit `max_depth`, increase `min_samples_leaf` / `min_samples_split`, use cross-validation, tune regularization (`subsample`, `colsample_bytree`, `learning_rate` in XGBoost), and evaluate on an untouched test set.
15. **What is `handle_unknown="ignore"` in `OneHotEncoder`, and why is it essential in production?**
    If a new customer upload contains a category never seen during training, `handle_unknown="ignore"` encodes it as an all-zero vector instead of crashing the inference pipeline.

### Python, Pandas & NumPy
16. **How did you fix the classic `TotalCharges` bug in the IBM Telco dataset?**
    New customers (`tenure == 0`) often have `" "` (blank space) in `TotalCharges`, causing Pandas to load the entire column as `object` (string). We trim strings, replace `""` with `np.nan`, convert via `pd.to_numeric(..., errors="coerce")`, and impute cleanly instead of dropping those customers.
17. **What is the difference between `.loc[]` and `.iloc[]` in Pandas?**
    `.loc[]` selects by explicit row/column labels or boolean masks; `.iloc[]` selects strictly by integer position (0-based index).
18. **Why use `.copy()` when slicing or cleaning DataFrames?**
    To avoid `SettingWithCopyWarning` and ensure the original raw uploaded DataFrame stays preserved for before-and-after auditing.
19. **How does `np.where` / `np.select` improve performance over `df.apply()`?**
    `np.where` and `np.select` perform vectorized C-level array operations across columns, whereas `df.apply(..., axis=1)` loops row-by-row in Python and is much slower on large datasets.
20. **Why save both the preprocessing `ColumnTransformer` and the estimator in one `Pipeline` via `joblib`?**
    Saving them together guarantees exact training-inference consistency: incoming raw features undergo the exact same imputation, scaling, and one-hot encoding column order without manual preprocessing bugs.

### Explainable AI (SHAP)
21. **What is SHAP, and what problem does it solve?**
    SHAP (SHapley Additive exPlanations) uses cooperative game theory to quantify how much each feature contributed to pushing a specific prediction above or below the baseline expected value. It bridges accuracy (from complex models like XGBoost) and business interpretability.
22. **What is the difference between global and local (individual) SHAP explanations?**
    Global SHAP aggregates `mean(|SHAP|)` across many customers to show which features matter most overall. Local SHAP explains *one specific customer's* prediction—showing which attributes pushed their risk up vs. down.
23. **Which SHAP explainers did you use and why?**
    `TreeExplainer` for fast exact explanations on tree models (Decision Tree, Random Forest, XGBoost), `LinearExplainer` for Logistic Regression, and `KernelExplainer` as a model-agnostic fallback for KNN and SVM.
24. **Does a high SHAP value mean that feature *causes* churn?**
    No. SHAP explains how the *model* used statistical associations in the data to arrive at its prediction; correlation/attribution in observational data does not prove causation.
25. **How did you handle one-hot encoded categorical features in SHAP explanations?**
    After computing SHAP values on encoded columns (e.g., `Contract_Month-to-month`, `Contract_Two year`), we group and sum their contributions back to the original feature (`Contract`) so business users see intuitive customer-level drivers.

### SQL, MySQL & System Design
26. **Why did you normalize the MySQL schema into 4 tables (`customers`, `model_info`, `prediction_history`, `prediction_results`)?**
    Normalization avoids duplicating customer profiles and model metadata in every prediction row. `prediction_history` tracks each batch/run, `prediction_results` stores individual risk scores linked via foreign keys, and indexes on `risk_category`, `churn_probability`, and `customer_code` keep filtering fast.
27. **What are primary keys, foreign keys, and indexes?**
    A primary key uniquely identifies each row (`id`); a foreign key enforces referential integrity between tables (`history_id` → `prediction_history.id`); an index speeds up `WHERE`, `JOIN`, and `ORDER BY` lookups at a small write-overhead cost.
28. **How do you prevent SQL injection in Python database code?**
    By using SQLAlchemy ORM queries and parameterized bindings rather than formatting user inputs directly into SQL strings.
29. **How do you manage database passwords securely in a GitHub project?**
    Store credentials in a `.env` file excluded via `.gitignore`, provide a template `.env.example`, and load values at runtime using `os.getenv()`.
30. **Why separate `src/` business logic from `pages/` Streamlit UI?**
    Keeping ML, cleaning, SHAP, and database code inside pure Python modules makes the logic reusable, testable with `pytest`, and deployable to another interface (like FastAPI) without rewriting core code.

### Business & Deployment
31. **How did you translate probabilities into business actions?**
    We map probabilities into configurable tiers (`<30%` Low, `30%–<70%` Medium, `>=70%` High) and pair them with rule-based retention playbooks (e.g., annual contract incentives for month-to-month high-MRR accounts, Auto-Pay nudges for electronic check users), while clearly noting that rules are heuristics rather than guaranteed outcomes.
32. **What is needed to deploy this Streamlit app to Streamlit Community Cloud with MySQL?**
    Push code to GitHub with `requirements.txt` and `.gitignore`, configure secrets in Streamlit Cloud, and point `MYSQL_HOST` to a cloud-hosted MySQL database (e.g., RDS, Aiven, Railway) rather than `localhost`.
