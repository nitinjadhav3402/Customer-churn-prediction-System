"""
Preprocessing pipeline builder using Scikit-learn ColumnTransformer & Pipeline,
feature type inference, and clearly labeled synthetic sample dataset helper.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.config import get_logger
from src.data_cleaning import detect_id_column, detect_target_column

logger = get_logger(__name__)


def infer_feature_types(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    id_col: Optional[str] = None,
) -> tuple[list[str], list[str]]:
    """
    Automatically identify numerical and categorical feature columns,
    excluding the target column and identifier column.
    """
    target_col = target_col or detect_target_column(df)
    id_col = id_col or detect_id_column(df)
    excluded = {c for c in [target_col, id_col] if c}

    feature_cols = [c for c in df.columns if c not in excluded]
    numeric_features = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_features = [
        c for c in feature_cols if c not in numeric_features
    ]
    return numeric_features, categorical_features


def build_preprocessing_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """
    Build an unfitted Scikit-learn ColumnTransformer for numerical & categorical features.
    Fitted strictly on training data inside the model pipeline to prevent data leakage.
    """
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    if not transformers:
        raise ValueError("No valid numerical or categorical features found for preprocessing.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean feature names from a fitted ColumnTransformer."""
    try:
        names = preprocessor.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        return []


def generate_sample_telco_dataset(n_rows: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a clearly labeled SYNTHETIC demonstration dataset matching the IBM Telco schema.
    Intended ONLY for testing and demonstration when the user has not yet uploaded
    their own CSV/Excel file.
    """
    rng = np.random.default_rng(random_state)

    customer_ids = [f"DEMO-{10000 + i}" for i in range(n_rows)]
    gender = rng.choice(["Female", "Male"], size=n_rows)
    senior = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])
    tenure = rng.integers(0, 73, size=n_rows)

    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.45, 0.55]),
    )
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n_rows, p=[0.34, 0.44, 0.22])

    def _inet_addon(prob_yes: float) -> np.ndarray:
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_rows, p=[prob_yes, 1.0 - prob_yes]),
        )

    online_security = _inet_addon(0.35)
    online_backup = _inet_addon(0.42)
    device_protection = _inet_addon(0.40)
    tech_support = _inet_addon(0.34)
    streaming_tv = _inet_addon(0.48)
    streaming_movies = _inet_addon(0.49)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.21, 0.24],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    base_charge = np.where(phone_service == "Yes", 20.0, 0.0)
    base_charge += np.where(multiple_lines == "Yes", 10.0, 0.0)
    base_charge += np.where(internet_service == "DSL", 25.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 50.0, 0.0)
    for addon in [online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]:
        base_charge += np.where(addon == "Yes", 8.0, 0.0)
    monthly_charges = np.round(base_charge + rng.normal(0.0, 4.5, size=n_rows), 2).clip(18.25, 118.75)

    total_charges_num = np.round(
        monthly_charges * np.maximum(tenure, 1) * rng.uniform(0.95, 1.05, size=n_rows), 2
    )
    # Introduce realistic Telco formatting quirk: blank string when tenure == 0
    total_charges_raw = [
        " " if t == 0 else f"{tc:.2f}"
        for t, tc in zip(tenure, total_charges_num)
    ]

    # Realistic probabilistic churn generation
    logit = (
        -1.35
        + 1.15 * (contract == "Month-to-month")
        - 0.70 * (contract == "One year")
        - 1.45 * (contract == "Two year")
        + 0.75 * (internet_service == "Fiber optic")
        + 0.45 * (payment_method == "Electronic check")
        + 0.35 * (paperless_billing == "Yes")
        + 0.30 * (senior == 1)
        - 0.45 * (online_security == "Yes")
        - 0.45 * (tech_support == "Yes")
        - 0.035 * tenure
        + 0.014 * (monthly_charges - 55.0)
        + rng.normal(0.0, 0.35, size=n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.uniform(0.0, 1.0, size=n_rows) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_raw,
            "Churn": churn,
        }
    )

    # Inject a few duplicates so the Data Management cleaning pipeline can demonstrate real detection
    if n_rows >= 20:
        df = pd.concat([df, df.iloc[[0, 5]]], ignore_index=True)

    return df
