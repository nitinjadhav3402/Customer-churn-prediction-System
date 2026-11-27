"""Integration tests for model training, persistence, individual & bulk prediction, and SHAP."""

from __future__ import annotations

from pathlib import Path

from src.data_cleaning import clean_dataset
from src.data_processing import generate_sample_telco_dataset
from src.feature_engineering import engineer_features
from src.model_training import load_model_bundle, save_model_bundle, train_and_evaluate_models
from src.prediction import predict_bulk_customers, predict_single_customer


def test_end_to_end_training_saving_and_prediction(tmp_path: Path):
    raw_df = generate_sample_telco_dataset(n_rows=180, random_state=123)
    cleaned_df, _ = clean_dataset(raw_df, target_col="Churn", id_col="customerID")
    eng_df, _ = engineer_features(cleaned_df)

    session = train_and_evaluate_models(
        df=eng_df,
        selected_algorithms=["Logistic Regression", "Random Forest"],
        target_col="Churn",
        id_col="customerID",
        test_size=0.25,
        cv_folds=3,
        imbalance_strategy="class_weight",
        tune_hyperparameters=False,
        random_state=42,
    )

    assert "Logistic Regression" in session["results_by_model"]
    assert "Random Forest" in session["results_by_model"]
    assert session["best_model_name"] in session["results_by_model"]

    artifact_path, meta = save_model_bundle(session, models_dir=tmp_path)
    assert artifact_path.exists()
    assert meta["feature_count"] == len(session["feature_columns"])

    loaded_bundle = load_model_bundle(artifact_path)

    # Individual prediction test (no Churn column provided)
    single_customer = {
        "customerID": "TEST-001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.5,
        "TotalCharges": 268.5,
    }
    ind_res = predict_single_customer(single_customer, loaded_bundle, include_shap=True)
    assert ind_res["predicted_label"] in {"Yes", "No"}
    assert 0.0 <= ind_res["churn_probability"] <= 1.0
    assert ind_res["risk_category"] in {"Low Risk", "Medium Risk", "High Risk"}

    # Bulk prediction test WITHOUT target Churn column
    bulk_input = raw_df.drop(columns=["Churn"]).head(15).copy()
    bulk_scored = predict_bulk_customers(bulk_input, loaded_bundle)
    assert len(bulk_scored) == 15
    assert "churn_probability" in bulk_scored.columns
    assert "risk_category" in bulk_scored.columns
    assert "recommended_action" in bulk_scored.columns
