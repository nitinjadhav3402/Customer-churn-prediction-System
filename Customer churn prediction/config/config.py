"""
Central configuration module for Customer Churn Prediction & Retention Analytics System.
Loads environment variables safely and exposes paths, thresholds, schemas, and logging setup.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory is project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env if present (never raises if absent)
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Directory paths
MODELS_DIR = BASE_DIR / "models"
EXPORTS_DIR = BASE_DIR / "exports"
REPORTS_DIR = BASE_DIR / "reports"
DATABASE_DIR = BASE_DIR / "database"
ASSETS_DIR = BASE_DIR / "assets"

for _dir in (MODELS_DIR, EXPORTS_DIR, REPORTS_DIR, DATABASE_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Application metadata
APP_TITLE = "ChurnIQ | Customer Churn Prediction & Retention Analytics"
APP_VERSION = "1.0.0"
APP_ENV = os.getenv("APP_ENV", "production")

# Upload & validation settings
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")

# Default Risk Thresholds (probability in [0.0, 1.0])
DEFAULT_LOW_RISK_MAX = 0.30
DEFAULT_HIGH_RISK_MIN = 0.70

# Default Retention Offer Settings (configurable in Settings / Retention pages)
DEFAULT_RETENTION_CONFIG = {
    "max_discount_pct": 15,
    "allow_contract_incentive": True,
    "allow_service_bundle_offer": True,
    "prioritize_high_clv_threshold": 65.0,
}

# Target column candidates for automatic detection
TARGET_COLUMN_CANDIDATES = [
    "Churn",
    "churn",
    "CHURN",
    "Churn_Flag",
    "Exited",
    "is_churn",
    "Attrition_Flag",
    "Target",
]

# Identifier column candidates excluded from modeling features
ID_COLUMN_CANDIDATES = [
    "customerID",
    "customer_id",
    "CustomerID",
    "customer_code",
    "id",
    "ID",
]

# IBM Telco Customer Churn standard schema reference
TELCO_INPUT_SCHEMA = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "tenure": (0, 120),
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
    "MonthlyCharges": (0.0, 1000.0),
    "TotalCharges": (0.0, 100000.0),
}

# Professional color palette for Plotly & Matplotlib charts
COLOR_PALETTE = {
    "primary": "#2563EB",
    "indigo": "#4F46E5",
    "purple": "#7C3AED",
    "retained": "#10B981",
    "churned": "#EF4444",
    "low_risk": "#059669",
    "medium_risk": "#D97706",
    "high_risk": "#DC2626",
    "neutral": "#64748B",
    "light_bg": "#F8FAFC",
}


def get_logger(name: str) -> logging.Logger:
    """Configure and return a module logger without leaking sensitive credentials."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        level_name = os.getenv("LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
