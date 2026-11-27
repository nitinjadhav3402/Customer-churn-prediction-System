"""
Customer risk classification using configurable probability thresholds.
"""

from __future__ import annotations

import pandas as pd

from config.config import DEFAULT_HIGH_RISK_MIN, DEFAULT_LOW_RISK_MAX


def classify_risk_probability(
    prob: float,
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    high_risk_min: float = DEFAULT_HIGH_RISK_MIN,
) -> str:
    """
    Assign a risk category based on churn probability:
    - Low Risk: prob < low_risk_max (default < 0.30)
    - Medium Risk: low_risk_max <= prob < high_risk_min (default 0.30 to < 0.70)
    - High Risk: prob >= high_risk_min (default >= 0.70)
    """
    if prob < low_risk_max:
        return "Low Risk"
    if prob < high_risk_min:
        return "Medium Risk"
    return "High Risk"


def apply_risk_classification(
    df: pd.DataFrame,
    prob_col: str = "churn_probability",
    low_risk_max: float = DEFAULT_LOW_RISK_MAX,
    high_risk_min: float = DEFAULT_HIGH_RISK_MIN,
) -> pd.DataFrame:
    """Return a copy of df with an updated `risk_category` column sorted or ready for filtering."""
    if low_risk_max >= high_risk_min:
        raise ValueError("Low-risk threshold must be strictly less than high-risk threshold.")
    out = df.copy()
    out["risk_category"] = out[prob_col].astype(float).apply(
        lambda p: classify_risk_probability(p, low_risk_max=low_risk_max, high_risk_min=high_risk_min)
    )
    return out


def summarize_risk_distribution(
    df: pd.DataFrame,
    risk_col: str = "risk_category",
    prob_col: str = "churn_probability",
) -> dict:
    """Compute counts and percentages across Low, Medium, and High risk tiers."""
    total = int(len(df))
    if total == 0 or risk_col not in df.columns:
        return {
            "total": 0,
            "low_count": 0,
            "medium_count": 0,
            "high_count": 0,
            "low_pct": 0.0,
            "medium_pct": 0.0,
            "high_pct": 0.0,
            "avg_probability": 0.0,
        }

    counts = df[risk_col].value_counts().to_dict()
    low = int(counts.get("Low Risk", 0))
    med = int(counts.get("Medium Risk", 0))
    high = int(counts.get("High Risk", 0))
    avg_prob = float(df[prob_col].mean()) if prob_col in df.columns else 0.0

    return {
        "total": total,
        "low_count": low,
        "medium_count": med,
        "high_count": high,
        "low_pct": round((low / total) * 100, 2),
        "medium_pct": round((med / total) * 100, 2),
        "high_pct": round((high / total) * 100, 2),
        "avg_probability": round(avg_prob, 4),
    }
