"""
Domain-driven Feature Engineering module for Customer Churn Analytics.
All engineered features are derived strictly from non-target input attributes
to guarantee zero target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.config import get_logger

logger = get_logger(__name__)

# Documentation explaining why each engineered feature improves churn modeling & business insight
ENGINEERED_FEATURE_DOCS = [
    {
        "Feature": "tenure_group",
        "Logic": "Bins tenure into 0-12m (New), 13-24m (Developing), 25-48m (Established), 49+m (Loyal)",
        "Business Rationale": "Churn is non-linear with tenure; new customers in their first 12 months typically exhibit the highest early attrition risk.",
    },
    {
        "Feature": "monthly_charge_category",
        "Logic": "Categorizes MonthlyCharges into Low (<35), Medium (35-70), High (>70)",
        "Business Rationale": "Captures price-sensitivity tiers without relying solely on raw linear charge scaling.",
    },
    {
        "Feature": "total_charges_per_tenure",
        "Logic": "TotalCharges / max(tenure, 1)",
        "Business Rationale": "Estimates historical average monthly spend and highlights discrepancies relative to current MonthlyCharges.",
    },
    {
        "Feature": "charge_growth_ratio",
        "Logic": "MonthlyCharges / max(total_charges_per_tenure, 1)",
        "Business Rationale": "Detects recent bill increases relative to historical average spend, a common trigger for price-driven churn.",
    },
    {
        "Feature": "contract_duration_months",
        "Logic": "Maps Month-to-month -> 1, One year -> 12, Two year -> 24",
        "Business Rationale": "Quantifies contractual lock-in duration numerically for tree and linear models.",
    },
    {
        "Feature": "service_subscription_count",
        "Logic": "Count of active add-on services (Phone, MultipleLines, Security, Backup, Protection, TechSupport, StreamingTV, StreamingMovies)",
        "Business Rationale": "Higher ecosystem adoption increases switching costs and correlates with stronger customer stickiness.",
    },
    {
        "Feature": "payment_type_category",
        "Logic": "Groups PaymentMethod into Automatic (Bank/Credit) vs Manual (Electronic/Mailed check)",
        "Business Rationale": "Automatic billing reduces friction and involuntary or forgotten-bill churn compared to manual check payments.",
    },
    {
        "Feature": "customer_value_segment",
        "Logic": "Segments customers using median-split tenure & MonthlyCharges (High-Value Loyal, High-Value New, Standard Loyal, Standard New)",
        "Business Rationale": "Helps retention teams prioritize high-MRR customers with low tenure before revenue is lost (computed strictly without target labels).",
    },
]

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def _safe_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Create domain-specific features without target leakage.
    Works on IBM Telco schema and gracefully skips features if source columns are absent.

    Returns:
        (df_engineered, list_of_created_feature_names)
    """
    out = df.copy()
    created: list[str] = []

    # 1. Tenure groups
    if "tenure" in out.columns:
        tenure_num = _safe_numeric(out["tenure"], 0.0).clip(lower=0.0)
        out["tenure_group"] = pd.cut(
            tenure_num,
            bins=[-0.01, 12, 24, 48, np.inf],
            labels=["0-12m (New)", "13-24m (Developing)", "25-48m (Established)", "49+m (Loyal)"],
        ).astype(str)
        created.append("tenure_group")

    # 2. Monthly charge categories
    if "MonthlyCharges" in out.columns:
        mc_num = _safe_numeric(out["MonthlyCharges"], 0.0).clip(lower=0.0)
        out["monthly_charge_category"] = pd.cut(
            mc_num,
            bins=[-0.01, 35.0, 70.0, np.inf],
            labels=["Low (<$35)", "Medium ($35-$70)", "High (>$70)"],
        ).astype(str)
        created.append("monthly_charge_category")

    # 3 & 4. Total charges per tenure & Charge growth ratio
    if "TotalCharges" in out.columns and "tenure" in out.columns:
        tc_num = _safe_numeric(out["TotalCharges"], 0.0).clip(lower=0.0)
        tenure_denom = _safe_numeric(out["tenure"], 0.0).clip(lower=1.0)
        out["total_charges_per_tenure"] = (tc_num / tenure_denom).round(2)
        created.append("total_charges_per_tenure")

        if "MonthlyCharges" in out.columns:
            mc_num = _safe_numeric(out["MonthlyCharges"], 0.0).clip(lower=0.0)
            hist_denom = out["total_charges_per_tenure"].clip(lower=1.0)
            out["charge_growth_ratio"] = (mc_num / hist_denom).round(3)
            created.append("charge_growth_ratio")

    # 5. Contract duration months
    if "Contract" in out.columns:
        contract_map = {
            "month-to-month": 1,
            "one year": 12,
            "two year": 24,
        }
        out["contract_duration_months"] = (
            out["Contract"].astype(str).str.strip().str.lower().map(contract_map).fillna(1).astype(int)
        )
        created.append("contract_duration_months")

    # 6. Service subscription count
    available_services = [c for c in SERVICE_COLUMNS if c in out.columns]
    if available_services:
        svc_count = pd.Series(0, index=out.index, dtype=int)
        for col in available_services:
            svc_count += out[col].astype(str).str.strip().str.lower().eq("yes").astype(int)
        out["service_subscription_count"] = svc_count
        created.append("service_subscription_count")

    # 7. Payment type category
    if "PaymentMethod" in out.columns:
        pm_lower = out["PaymentMethod"].astype(str).str.strip().str.lower()
        out["payment_type_category"] = np.where(
            pm_lower.str.contains("automatic"),
            "Automatic Payment",
            np.where(pm_lower.str.contains("electronic"), "Electronic Manual", "Mailed/Other Manual"),
        )
        created.append("payment_type_category")

    # 8. Customer value segment (strictly tenure + MonthlyCharges, zero target leakage)
    if "tenure" in out.columns and "MonthlyCharges" in out.columns:
        tenure_num = _safe_numeric(out["tenure"], 0.0)
        mc_num = _safe_numeric(out["MonthlyCharges"], 0.0)
        high_spend = mc_num >= 65.0
        long_tenure = tenure_num >= 24.0
        out["customer_value_segment"] = np.select(
            [
                high_spend & long_tenure,
                high_spend & ~long_tenure,
                ~high_spend & long_tenure,
            ],
            [
                "High-Value Loyal",
                "High-Value Early Tenure",
                "Standard Loyal",
            ],
            default="Standard Early Tenure",
        )
        created.append("customer_value_segment")

    return out, created


def get_feature_engineering_docs() -> pd.DataFrame:
    """Return a structured DataFrame documenting all engineered features and their rationale."""
    return pd.DataFrame(ENGINEERED_FEATURE_DOCS)
