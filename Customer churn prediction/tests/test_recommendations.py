"""Unit tests for risk classification thresholds and rule-based retention engine."""

from __future__ import annotations

import pandas as pd
import pytest

from src.recommendation_engine import generate_bulk_recommendations, generate_customer_recommendation
from src.risk_classification import apply_risk_classification, classify_risk_probability, summarize_risk_distribution


def test_risk_classification_thresholds():
    assert classify_risk_probability(0.12) == "Low Risk"
    assert classify_risk_probability(0.30) == "Medium Risk"
    assert classify_risk_probability(0.69) == "Medium Risk"
    assert classify_risk_probability(0.70) == "High Risk"

    df = pd.DataFrame({"churn_probability": [0.10, 0.45, 0.85]})
    classified = apply_risk_classification(df, low_risk_max=0.25, high_risk_min=0.75)
    assert classified["risk_category"].tolist() == ["Low Risk", "Medium Risk", "High Risk"]

    summary = summarize_risk_distribution(classified)
    assert summary["total"] == 3
    assert summary["high_count"] == 1
    assert summary["medium_count"] == 1
    assert summary["low_count"] == 1

    with pytest.raises(ValueError):
        apply_risk_classification(df, low_risk_max=0.80, high_risk_min=0.50)


def test_retention_recommendation_engine_rules():
    high_risk_customer = {
        "Contract": "Month-to-month",
        "tenure": 4,
        "MonthlyCharges": 92.0,
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "PaperlessBilling": "Yes",
    }
    rec = generate_customer_recommendation(high_risk_customer, churn_probability=0.84, risk_category="High Risk")
    assert rec["priority"] == "Critical"
    assert "1-year contract upgrade" in rec["recommended_action"]
    assert "not guarantee" in rec["disclaimer"].lower()

    low_risk_customer = {
        "Contract": "Two year",
        "tenure": 48,
        "MonthlyCharges": 45.0,
        "PaymentMethod": "Bank transfer (automatic)",
        "InternetService": "DSL",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "PaperlessBilling": "No",
    }
    rec_low = generate_customer_recommendation(low_risk_customer, churn_probability=0.11, risk_category="Low Risk")
    assert rec_low["priority"] == "Low"

    bulk_df = pd.DataFrame(
        [
            {**high_risk_customer, "churn_probability": 0.84, "risk_category": "High Risk"},
            {**low_risk_customer, "churn_probability": 0.11, "risk_category": "Low Risk"},
        ]
    )
    out = generate_bulk_recommendations(bulk_df)
    assert "retention_priority" in out.columns
    assert "recommended_action" in out.columns
    assert len(out) == 2
