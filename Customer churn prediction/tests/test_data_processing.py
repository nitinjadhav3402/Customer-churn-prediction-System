"""Unit tests for data validation, cleaning, missing value handling, and feature engineering."""

from __future__ import annotations

import io
import pandas as pd
import pytest

from src.data_cleaning import (
    DataValidationError,
    audit_dataset,
    clean_dataset,
    detect_target_column,
    validate_and_load_file,
)
from src.data_processing import build_preprocessing_pipeline, generate_sample_telco_dataset, infer_feature_types
from src.feature_engineering import engineer_features


def test_validate_and_load_rejects_empty_and_invalid_extension():
    empty_buf = io.BytesIO(b"")
    empty_buf.name = "empty.csv"
    with pytest.raises(DataValidationError):
        validate_and_load_file(empty_buf)

    bad_buf = io.BytesIO(b"some text")
    bad_buf.name = "notes.txt"
    with pytest.raises(DataValidationError):
        validate_and_load_file(bad_buf)


def test_validate_and_load_handles_csv_disguised_as_xls_and_xlsx():
    csv_payload = b"customerID,tenure,MonthlyCharges,Churn\nC1,5,70.5,Yes\nC2,24,45.0,No\n"
    disguised_buf = io.BytesIO(csv_payload)
    disguised_buf.name = "Telco-Customer-Churn.csv.xls"

    loaded_df, meta = validate_and_load_file(disguised_buf)
    assert meta["rows"] == 2
    assert meta["columns"] == 4
    assert list(loaded_df.columns) == ["customerID", "tenure", "MonthlyCharges", "Churn"]

    # Also test genuine xlsx bytes saved with .xls extension
    xlsx_buf = io.BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        loaded_df.to_excel(writer, index=False)
    xlsx_buf.seek(0)
    xlsx_buf.name = "misnamed_excel.xls"
    loaded_xlsx, meta_xlsx = validate_and_load_file(xlsx_buf)
    assert meta_xlsx["rows"] == 2
    assert meta_xlsx["columns"] == 4


def test_clean_dataset_handles_telco_blank_total_charges_and_duplicates():
    raw_df = generate_sample_telco_dataset(n_rows=60, random_state=7)
    original_copy = raw_df.copy()

    assert detect_target_column(raw_df) == "Churn"
    audit = audit_dataset(raw_df, target_col="Churn")
    assert audit["duplicate_rows"] >= 2

    cleaned_df, report = clean_dataset(
        raw_df,
        target_col="Churn",
        id_col="customerID",
        missing_numeric_strategy="median",
        missing_categorical_strategy="mode",
        remove_duplicates=True,
    )

    # Original DataFrame must remain untouched
    assert raw_df.equals(original_copy)
    # TotalCharges coerced to numeric and blank strings handled
    assert pd.api.types.is_numeric_dtype(cleaned_df["TotalCharges"])
    assert cleaned_df["TotalCharges"].isna().sum() == 0
    # Duplicates removed
    assert report["duplicates_removed"] >= 2
    assert cleaned_df.duplicated().sum() == 0


def test_feature_engineering_adds_expected_features_without_leakage():
    raw_df = generate_sample_telco_dataset(n_rows=40, random_state=11)
    cleaned_df, _ = clean_dataset(raw_df, target_col="Churn", id_col="customerID")
    eng_df, created = engineer_features(cleaned_df)

    expected = {
        "tenure_group",
        "monthly_charge_category",
        "total_charges_per_tenure",
        "charge_growth_ratio",
        "contract_duration_months",
        "service_subscription_count",
        "payment_type_category",
        "customer_value_segment",
    }
    assert expected.issubset(set(created))
    assert expected.issubset(set(eng_df.columns))

    num_cols, cat_cols = infer_feature_types(eng_df, target_col="Churn", id_col="customerID")
    assert "Churn" not in num_cols and "Churn" not in cat_cols
    assert "customerID" not in num_cols and "customerID" not in cat_cols

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    X_trans = preprocessor.fit_transform(eng_df[num_cols + cat_cols])
    assert X_trans.shape[0] == len(eng_df)
    assert X_trans.shape[1] >= len(num_cols)
