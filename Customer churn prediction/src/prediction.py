"""
Individual and Bulk Customer Churn Prediction service.
Applies cleaning, automatic feature engineering, pipeline scoring,
risk classification, SHAP driver extraction (when available), and retention recommendations.
"""

from __future__ import annotations

import io
from typing import Any, Optional

import numpy as np
import pandas as pd

from config.config import DEFAULT_HIGH_RISK_MIN, DEFAULT_LOW_RISK_MAX, get_logger
from src.data_cleaning import clean_dataset, detect_id_column, detect_target_column
from src.explainability import SHAP_AVAILABLE, explain_single_instance
from src.feature_engineering import engineer_features
from src.recommendation_engine import generate_bulk_recommendations, generate_customer_recommendation
from src.risk_classification import apply_risk_classification, classify_risk_probability

logger = get_logger(__name__)

# Engineered feature names that can be derived dynamically from raw Telco columns
DERIVED_ENGINEERED_COLUMNS = {
    "tenure_group",
    "monthly_charge_category",
    "total_charges_per_tenure",
    "charge_growth_ratio",
    "contract_duration_months",
    "service_subscription_count",
    "payment_type_category",
    "customer_value_segment",
}


def prepare_prediction_features(
    input_df: pd.DataFrame,
    expected_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean incoming prediction data (without requiring target column),
    run feature engineering, validate required columns, and align exact feature order.

    Returns:
        (display_df_with_ids, X_model_ready)
    """
    if input_df is None or input_df.empty:
        raise ValueError("Input data for prediction is empty.")

    target_col = detect_target_column(input_df)
    id_col = detect_id_column(input_df)

    # Clean without dropping rows unnecessarily
    cleaned_df, _ = clean_dataset(
        input_df,
        target_col=target_col,
        id_col=id_col,
        missing_numeric_strategy="median",
        missing_categorical_strategy="mode",
        remove_duplicates=False,
        outlier_strategy="none",
        drop_rows_with_missing_target=False,
    )

    engineered_df, _ = engineer_features(cleaned_df)

    missing_cols = [c for c in expected_features if c not in engineered_df.columns]
    if missing_cols:
        raise ValueError(
            "Uploaded dataset is missing required model input column(s): "
            + ", ".join(missing_cols)
        )

    X_ready = engineered_df[expected_features].copy()
    return engineered_df, X_ready


def _score_probabilities(pipeline: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    preds = pipeline.predict(X)
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        raw = pipeline.decision_function(X)
        probs = 1.0 / (1.0 + np.exp(-raw))
    else:
        probs = preds.astype(float)
    return np.asarray(preds).astype(int), np.asarray(probs).astype(float)


def predict_single_customer(
    customer_data: dict[str, Any],
    bundle: dict[str, Any],
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    high_risk_min: float = DEFAULT_HIGH_RISK_MIN,
    retention_config: Optional[dict[str, Any]] = None,
    include_shap: bool = True,
) -> dict[str, Any]:
    """
    Predict churn probability, risk tier, top SHAP churn factors, and retention plan
    for a single customer profile.
    """
    raw_df = pd.DataFrame([customer_data])
    engineered_df, X_ready = prepare_prediction_features(raw_df, bundle["feature_columns"])

    preds, probs = _score_probabilities(bundle["pipeline"], X_ready)
    pred_int = int(preds[0])
    prob_val = float(probs[0])
    pred_label = "Yes" if pred_int == 1 else "No"
    risk_category = classify_risk_probability(
        prob_val, low_risk_max=low_risk_max, high_risk_min=high_risk_min
    )

    recommendation = generate_customer_recommendation(
        customer=customer_data,
        churn_probability=prob_val,
        risk_category=risk_category,
        retention_config=retention_config,
    )

    shap_details = None
    shap_error = None
    if include_shap and SHAP_AVAILABLE:
        try:
            shap_details = explain_single_instance(bundle, X_ready, top_n=8)
        except Exception as exc:
            shap_error = str(exc)
            logger.warning("Individual SHAP explanation unavailable: %s", exc)
    elif include_shap and not SHAP_AVAILABLE:
        shap_error = "SHAP package is not installed."

    return {
        "predicted_churn": pred_int,
        "predicted_label": pred_label,
        "churn_probability": round(prob_val, 4),
        "churn_probability_pct": round(prob_val * 100, 2),
        "risk_category": risk_category,
        "recommendation": recommendation,
        "shap_details": shap_details,
        "shap_error": shap_error,
        "engineered_profile": engineered_df,
        "model_version": bundle.get("model_version", "unknown"),
        "model_name": bundle.get("model_name", "unknown"),
    }


def predict_bulk_customers(
    input_df: pd.DataFrame,
    bundle: dict[str, Any],
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    high_risk_min: float = DEFAULT_HIGH_RISK_MIN,
    retention_config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Run batch churn predictions, risk classification, and retention recommendations
    for a DataFrame of customers (target column is NOT required).
    """
    engineered_df, X_ready = prepare_prediction_features(input_df, bundle["feature_columns"])
    preds, probs = _score_probabilities(bundle["pipeline"], X_ready)

    results = input_df.copy().reset_index(drop=True)
    # Keep engineered convenience columns if not already present? Keep output clean with predictions first
    results["predicted_churn"] = preds
    results["predicted_label"] = np.where(preds == 1, "Yes", "No")
    results["churn_probability"] = np.round(probs, 4)
    results["churn_probability_pct"] = np.round(probs * 100, 2)
    results["model_version"] = bundle.get("model_version", "unknown")

    results = apply_risk_classification(
        results,
        prob_col="churn_probability",
        low_risk_max=low_risk_max,
        high_risk_min=high_risk_min,
    )

    results = generate_bulk_recommendations(
        results,
        prob_col="churn_probability",
        risk_col="risk_category",
        retention_config=retention_config,
    )

    results = results.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    return results


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buf.getvalue()
