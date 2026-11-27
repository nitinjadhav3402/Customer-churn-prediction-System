"""
Data validation, auditing, and cleaning utilities.
Supports IBM Telco Customer Churn format and general tabular CSV/Excel datasets.
Never silently deletes important records; returns detailed before-and-after audit reports.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from config.config import (
    ALLOWED_EXTENSIONS,
    ID_COLUMN_CANDIDATES,
    MAX_UPLOAD_MB,
    TARGET_COLUMN_CANDIDATES,
    get_logger,
)

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when an uploaded or provided dataset fails validation checks."""


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes with UTF-8 / Latin-1 fallback and automatic delimiter detection fallback."""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError:
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, sep=None, engine="python")
            except Exception:
                continue
    return pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")


def _read_excel_or_fallback(raw_bytes: bytes, ext: str, filename: str) -> pd.DataFrame:
    """
    Parse Excel files safely, inspecting file signatures so misnamed files
    (such as plain-text CSVs saved as `.csv.xls`, `.xlsx` saved as `.xls`, or HTML tables)
    load cleanly instead of failing with 'Excel file format cannot be determined'.
    """
    header = raw_bytes[:8]

    # OOXML (.xlsx / .xlsm) files are ZIP archives starting with PK\x03\x04
    if header.startswith(b"PK\x03\x04"):
        return pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")

    # Legacy binary BIFF (.xls) files start with D0 CF 11 E0
    if header.startswith(b"\xD0\xCF\x11\xE0"):
        try:
            return pd.read_excel(io.BytesIO(raw_bytes), engine="xlrd")
        except ImportError as exc:
            raise DataValidationError(
                f"'{filename}' is a legacy binary .xls file, which requires the `xlrd` package. "
                "Please install `xlrd` (`pip install xlrd`) or re-save the file as `.csv` or `.xlsx`."
            ) from exc

    # HTML tables sometimes exported with `.xls` extension
    snippet = raw_bytes[:512].lstrip().lower()
    if snippet.startswith(b"<html") or snippet.startswith(b"<!doctype") or b"<table" in snippet:
        try:
            tables = pd.read_html(io.BytesIO(raw_bytes))
            if tables:
                return tables[0]
        except Exception:
            pass

    # Plain-text CSV saved with `.csv.xls` or `.xls` extension (common browser/Excel download artifact)
    try:
        df_csv = _read_csv_bytes(raw_bytes)
        if not df_csv.empty and df_csv.shape[1] >= 2:
            logger.info("Loaded '%s' using CSV fallback parser (plain-text content inside %s).", filename, ext)
            return df_csv
    except Exception:
        pass

    # Final attempt with openpyxl in case of non-standard header
    return pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")


def validate_and_load_file(
    file_source: Union[str, Path, io.BytesIO, Any],
    filename: Optional[str] = None,
    max_size_mb: int = MAX_UPLOAD_MB,
) -> tuple[pd.DataFrame, dict]:
    """
    Validate extension, file size, and parse CSV/Excel into a DataFrame.
    Returns (df, file_metadata).
    """
    if file_source is None:
        raise DataValidationError("No file was provided.")

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise DataValidationError(f"File not found: {path}")
        resolved_name = filename or path.name
        size_bytes = path.stat().st_size
        raw_bytes = path.read_bytes()
    else:
        resolved_name = filename or getattr(file_source, "name", "uploaded_file.csv")
        if hasattr(file_source, "getvalue"):
            raw_bytes = file_source.getvalue()
        elif hasattr(file_source, "read"):
            file_source.seek(0)
            raw_bytes = file_source.read()
        else:
            raise DataValidationError("Unsupported file object provided.")
        size_bytes = len(raw_bytes)

    if size_bytes == 0:
        raise DataValidationError(f"The file '{resolved_name}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise DataValidationError(
            f"File size ({size_bytes / (1024 * 1024):.2f} MB) exceeds the {max_size_mb} MB limit."
        )

    ext = Path(resolved_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DataValidationError(
            f"Unsupported file type '{ext}'. Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}."
        )

    try:
        if ext == ".csv":
            df = _read_csv_bytes(raw_bytes)
        else:
            df = _read_excel_or_fallback(raw_bytes, ext=ext, filename=resolved_name)
    except DataValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"The file '{resolved_name}' contains no readable columns or rows.") from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to parse '{resolved_name}': {exc}") from exc

    if df.empty or df.shape[1] == 0:
        raise DataValidationError(f"The dataset '{resolved_name}' has 0 rows or 0 columns.")

    # Clean up completely unnamed index artifacts if exported from Excel/Pandas
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols and len(unnamed_cols) < df.shape[1]:
        df = df.drop(columns=unnamed_cols)

    metadata = {
        "filename": resolved_name,
        "extension": ext,
        "size_kb": round(size_bytes / 1024, 2),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }
    return df, metadata


def detect_target_column(df: pd.DataFrame) -> Optional[str]:
    """Identify the likely churn target column automatically if present."""
    col_map = {str(c).lower(): c for c in df.columns}
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in col_map:
            return col_map[candidate.lower()]
    return None


def detect_id_column(df: pd.DataFrame) -> Optional[str]:
    """Identify a unique customer identifier column if present."""
    col_map = {str(c).lower(): c for c in df.columns}
    for candidate in ID_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in col_map:
            return col_map[candidate.lower()]
    return None


def _count_blank_strings(series: pd.Series) -> int:
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return 0
    return int(series.dropna().astype(str).str.strip().eq("").sum())


def _is_numeric_like_object(series: pd.Series, min_ratio: float = 0.85) -> bool:
    """Check whether a string/object column predominantly contains numeric values."""
    if pd.api.types.is_numeric_dtype(series):
        return False
    non_blank = series.dropna().astype(str).str.strip()
    non_blank = non_blank[non_blank != ""]
    if len(non_blank) == 0:
        return False
    parsed = pd.to_numeric(non_blank, errors="coerce")
    return float(parsed.notna().mean()) >= min_ratio


def detect_outliers_iqr(df: pd.DataFrame, exclude_cols: Optional[list[str]] = None) -> pd.DataFrame:
    """Detect outliers using the 1.5 * IQR rule across continuous numerical columns."""
    exclude = set(exclude_cols or [])
    rows = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in exclude:
            continue
        series = df[col].dropna()
        if series.nunique() <= 2:
            # Skip binary flags like SeniorCitizen (0/1)
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "Column": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
                "Outlier Count": outlier_count,
                "Outlier %": round((outlier_count / len(series)) * 100, 2) if len(series) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def audit_dataset(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """Produce a comprehensive data quality audit without mutating the input DataFrame."""
    total_rows, total_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())

    col_audit = []
    whitespace_issues = 0
    inconsistency_notes = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        blank_count = _count_blank_strings(series)
        whitespace_issues += blank_count

        # Detect leading/trailing spaces or case variants in categoricals
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna().astype(str)
            has_untrimmed = int((non_null != non_null.str.strip()).sum())
            if has_untrimmed > 0:
                inconsistency_notes.append(f"`{col}` has {has_untrimmed} value(s) with leading/trailing spaces.")
            if _is_numeric_like_object(series):
                inconsistency_notes.append(
                    f"`{col}` is stored as text but appears numeric (e.g., blank strings preventing numeric dtype)."
                )
            lower_unique = non_null.str.strip().str.lower().nunique()
            raw_unique = non_null.nunique()
            if raw_unique > lower_unique:
                inconsistency_notes.append(
                    f"`{col}` has mixed-casing or whitespace category variants ({raw_unique} raw vs {lower_unique} normalized)."
                )

        col_audit.append(
            {
                "Column": col,
                "Data Type": str(series.dtype),
                "Non-Null": int(series.notna().sum()),
                "Missing (NaN)": null_count,
                "Blank Strings": blank_count,
                "Total Missing %": round(((null_count + blank_count) / total_rows) * 100, 2) if total_rows else 0.0,
                "Unique Values": int(series.nunique(dropna=True)),
            }
        )

    id_col = detect_id_column(df)
    exclude_outlier = [c for c in [target_col, id_col] if c]
    outliers_df = detect_outliers_iqr(df, exclude_cols=exclude_outlier)

    return {
        "rows": int(total_rows),
        "columns": int(total_cols),
        "duplicate_rows": duplicate_rows,
        "total_nulls": int(df.isna().sum().sum()),
        "total_blank_strings": int(whitespace_issues),
        "column_summary": pd.DataFrame(col_audit),
        "inconsistencies": inconsistency_notes,
        "outliers": outliers_df,
        "detected_target": detect_target_column(df),
        "detected_id": id_col,
    }


def normalize_target_values(series: pd.Series) -> pd.Series:
    """Standardize common binary churn target encodings to integer 0/1 when unambiguous."""
    if pd.api.types.is_numeric_dtype(series):
        uniq = set(series.dropna().unique().tolist())
        if uniq.issubset({0, 1, 0.0, 1.0}):
            return series.astype("Int64")
        return series

    mapping = {
        "yes": 1,
        "y": 1,
        "true": 1,
        "1": 1,
        "churn": 1,
        "churned": 1,
        "attrited customer": 1,
        "exited": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "0": 0,
        "retained": 0,
        "existing customer": 0,
        "stayed": 0,
    }
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(mapping)
    # Only convert if all non-null values map cleanly
    non_null_mask = series.notna()
    if mapped[non_null_mask].notna().all():
        return mapped.astype("Int64")
    return series


def clean_dataset(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    id_col: Optional[str] = None,
    missing_numeric_strategy: str = "median",
    missing_categorical_strategy: str = "mode",
    remove_duplicates: bool = True,
    normalize_strings: bool = True,
    coerce_numeric_strings: bool = True,
    outlier_strategy: str = "none",
    drop_rows_with_missing_target: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Clean the dataset safely while preserving the original input DataFrame.

    Parameters:
        missing_numeric_strategy: 'median', 'mean', 'zero', or 'drop_rows'
        missing_categorical_strategy: 'mode', 'missing_label', or 'drop_rows'
        outlier_strategy: 'none' (default, keeps all values) or 'iqr_cap' (winsorizes to IQR bounds)

    Returns:
        (cleaned_df, cleaning_report)
    """
    if df is None or df.empty:
        raise DataValidationError("Cannot clean an empty dataset.")

    before_audit = audit_dataset(df, target_col=target_col)
    cleaned = df.copy()
    actions_taken: list[str] = []

    # 1. Strip whitespace and turn blank strings into NaN
    if normalize_strings:
        str_cols = cleaned.select_dtypes(include=["object", "string"]).columns
        blank_converted = 0
        for col in str_cols:
            stripped = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())
            blank_mask = stripped.eq("")
            blank_converted += int(blank_mask.sum())
            cleaned[col] = stripped.mask(blank_mask, np.nan)
        if blank_converted > 0:
            actions_taken.append(f"Converted {blank_converted} blank/whitespace-only string cell(s) to missing (NaN).")

    # 2. Coerce numeric-like text columns (e.g., IBM Telco TotalCharges)
    if coerce_numeric_strings:
        converted_cols = []
        for col in cleaned.columns:
            if col in {target_col, id_col}:
                continue
            if _is_numeric_like_object(cleaned[col]):
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                converted_cols.append(col)
        if converted_cols:
            actions_taken.append(f"Converted numeric-text column(s) to numeric dtype: {', '.join(converted_cols)}.")

    # 3. Standardize SeniorCitizen if present as 0/1 float/object
    if "SeniorCitizen" in cleaned.columns and not pd.api.types.is_integer_dtype(cleaned["SeniorCitizen"]):
        mapped_sc = cleaned["SeniorCitizen"].replace({"Yes": 1, "No": 0, "yes": 1, "no": 0})
        numeric_sc = pd.to_numeric(mapped_sc, errors="coerce")
        if numeric_sc.notna().sum() == cleaned["SeniorCitizen"].notna().sum():
            cleaned["SeniorCitizen"] = numeric_sc.round().astype("Int64")
            actions_taken.append("Standardized `SeniorCitizen` column to integer (0/1).")

    # 4. Handle target column missing values explicitly
    if target_col and target_col in cleaned.columns:
        missing_target = int(cleaned[target_col].isna().sum())
        if missing_target > 0 and drop_rows_with_missing_target:
            cleaned = cleaned.dropna(subset=[target_col]).reset_index(drop=True)
            actions_taken.append(
                f"Removed {missing_target} row(s) missing the target column `{target_col}` to prevent invalid training labels."
            )

    # 5. Remove exact duplicate rows (and duplicate IDs if exact)
    duplicates_removed = 0
    if remove_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            duplicates_removed = dup_count
            actions_taken.append(f"Removed {dup_count} exact duplicate row(s).")

    # 6. Impute or handle missing feature values
    rows_dropped_for_missing = 0
    if missing_numeric_strategy == "drop_rows" or missing_categorical_strategy == "drop_rows":
        before_drop = len(cleaned)
        feature_cols = [c for c in cleaned.columns if c not in {target_col, id_col}]
        cleaned = cleaned.dropna(subset=feature_cols).reset_index(drop=True)
        rows_dropped_for_missing = before_drop - len(cleaned)
        if rows_dropped_for_missing > 0:
            actions_taken.append(f"Dropped {rows_dropped_for_missing} row(s) containing missing feature values.")
    else:
        num_cols = [c for c in cleaned.select_dtypes(include=[np.number]).columns if c not in {target_col, id_col}]
        cat_cols = [c for c in cleaned.columns if c not in num_cols and c not in {target_col, id_col}]

        imputed_num_cells = 0
        for col in num_cols:
            n_miss = int(cleaned[col].isna().sum())
            if n_miss == 0:
                continue
            if missing_numeric_strategy == "mean":
                fill_val = float(cleaned[col].mean())
            elif missing_numeric_strategy == "zero":
                fill_val = 0.0
            else:
                fill_val = float(cleaned[col].median())
            # Special Telco domain safety: if tenure == 0 and TotalCharges is NaN, 0 is also accurate; median/0 both safe
            if pd.isna(fill_val):
                fill_val = 0.0
            cleaned[col] = cleaned[col].fillna(fill_val)
            imputed_num_cells += n_miss
        if imputed_num_cells > 0:
            actions_taken.append(
                f"Imputed {imputed_num_cells} missing numerical value(s) using `{missing_numeric_strategy}`."
            )

        imputed_cat_cells = 0
        for col in cat_cols:
            n_miss = int(cleaned[col].isna().sum())
            if n_miss == 0:
                continue
            if missing_categorical_strategy == "missing_label":
                fill_val = "Missing"
            else:
                modes = cleaned[col].mode(dropna=True)
                fill_val = modes.iloc[0] if not modes.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)
            imputed_cat_cells += n_miss
        if imputed_cat_cells > 0:
            actions_taken.append(
                f"Imputed {imputed_cat_cells} missing categorical value(s) using `{missing_categorical_strategy}`."
            )

    # 7. Optional IQR outlier capping (never silently drops records)
    capped_cols = []
    if outlier_strategy == "iqr_cap":
        for col in cleaned.select_dtypes(include=[np.number]).columns:
            if col in {target_col, id_col}:
                continue
            if cleaned[col].nunique() <= 2:
                continue
            q1 = float(cleaned[col].quantile(0.25))
            q3 = float(cleaned[col].quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            clipped_count = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
            if clipped_count > 0:
                cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
                capped_cols.append(f"{col} ({clipped_count})")
        if capped_cols:
            actions_taken.append(f"Capped IQR outliers in: {', '.join(capped_cols)}.")

    # Ensure standard integer/float dtypes (avoid pandas nullable Int64 issues with sklearn/xgboost)
    for col in cleaned.select_dtypes(include=["Int64", "Float64"]).columns:
        if pd.api.types.is_integer_dtype(cleaned[col]) and cleaned[col].isna().sum() == 0:
            cleaned[col] = cleaned[col].astype("int64")
        else:
            cleaned[col] = cleaned[col].astype("float64")

    after_audit = audit_dataset(cleaned, target_col=target_col)

    report = {
        "before_rows": before_audit["rows"],
        "before_columns": before_audit["columns"],
        "before_nulls": before_audit["total_nulls"],
        "before_blanks": before_audit["total_blank_strings"],
        "before_duplicates": before_audit["duplicate_rows"],
        "after_rows": after_audit["rows"],
        "after_columns": after_audit["columns"],
        "after_nulls": after_audit["total_nulls"],
        "after_blanks": after_audit["total_blank_strings"],
        "after_duplicates": after_audit["duplicate_rows"],
        "duplicates_removed": duplicates_removed,
        "rows_dropped_for_missing": rows_dropped_for_missing,
        "actions_taken": actions_taken or ["No cleaning modifications were required; dataset was already clean."],
    }
    return cleaned, report
