"""
MySQL Database Operations using SQLAlchemy ORM and parameterized queries.
Implements CRUD for Customers, Model Info registration, Prediction History,
and Prediction Results. Gracefully reports when MySQL is unconfigured/unavailable.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    desc,
    func,
)
from sqlalchemy.orm import relationship

from config.config import get_logger
from config.database import Base, get_engine, get_session_factory, test_connection

logger = get_logger(__name__)


class CustomerRecord(Base):
    __tablename__ = "customers"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    customer_code = Column(String(64), nullable=False, unique=True, index=True)
    gender = Column(String(20))
    senior_citizen = Column(Integer, nullable=False, default=0)
    partner = Column(String(10))
    dependents = Column(String(10))
    tenure = Column(Integer, nullable=False, default=0, index=True)
    phone_service = Column(String(20))
    multiple_lines = Column(String(30))
    internet_service = Column(String(30))
    online_security = Column(String(30))
    online_backup = Column(String(30))
    device_protection = Column(String(30))
    tech_support = Column(String(30))
    streaming_tv = Column(String(30))
    streaming_movies = Column(String(30))
    contract = Column(String(30), index=True)
    paperless_billing = Column(String(10))
    payment_method = Column(String(50), index=True)
    monthly_charges = Column(Numeric(10, 2), nullable=False, default=0.00)
    total_charges = Column(Numeric(12, 2), nullable=False, default=0.00)
    actual_churn = Column(String(10))
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class ModelInfoRecord(Base):
    __tablename__ = "model_info"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    model_version = Column(String(64), nullable=False, unique=True)
    model_name = Column(String(100), nullable=False, index=True)
    algorithm = Column(String(100), nullable=False)
    imbalance_strategy = Column(String(50), nullable=False, default="none")
    accuracy = Column(Numeric(6, 4))
    precision_score = Column(Numeric(6, 4))
    recall_score = Column(Numeric(6, 4))
    f1_score = Column(Numeric(6, 4))
    roc_auc = Column(Numeric(6, 4))
    feature_count = Column(Integer, nullable=False, default=0)
    training_rows = Column(Integer, nullable=False, default=0)
    artifact_path = Column(String(255))
    config_json = Column(Text)
    is_active = Column(Integer, nullable=False, default=0, index=True)
    trained_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class PredictionHistoryRecord(Base):
    __tablename__ = "prediction_history"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    batch_id = Column(String(64), nullable=False, unique=True)
    prediction_mode = Column(Enum("individual", "bulk", name="prediction_mode_enum"), nullable=False, default="individual")
    model_version = Column(String(64), ForeignKey("model_info.model_version"), nullable=False)
    total_records = Column(Integer, nullable=False, default=1)
    high_risk_count = Column(Integer, nullable=False, default=0)
    medium_risk_count = Column(Integer, nullable=False, default=0)
    low_risk_count = Column(Integer, nullable=False, default=0)
    predicted_churn_count = Column(Integer, nullable=False, default=0)
    source_filename = Column(String(255))
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)

    results = relationship("PredictionResultRecord", back_populates="history", cascade="all, delete-orphan")


class PredictionResultRecord(Base):
    __tablename__ = "prediction_results"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    history_id = Column(BigInteger, ForeignKey("prediction_history.id", ondelete="CASCADE"), nullable=False)
    customer_id = Column(BigInteger, ForeignKey("customers.id", ondelete="SET NULL"), nullable=True)
    customer_code = Column(String(64), index=True)
    predicted_churn = Column(Integer, nullable=False)
    predicted_label = Column(String(10), nullable=False)
    churn_probability = Column(Numeric(6, 4), nullable=False, index=True)
    risk_category = Column(
        Enum("Low Risk", "Medium Risk", "High Risk", name="risk_category_enum"),
        nullable=False,
        index=True,
    )
    top_factors_json = Column(Text)
    recommended_action = Column(String(255))
    recommendation_priority = Column(String(30))
    model_version = Column(String(64), nullable=False)
    predicted_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)

    history = relationship("PredictionHistoryRecord", back_populates="results")


def initialize_database_tables() -> tuple[bool, str]:
    """Create database tables via SQLAlchemy metadata if MySQL is reachable."""
    ok, msg = test_connection()
    if not ok:
        return False, msg
    engine = get_engine()
    if engine is None:
        return False, "Database engine is unavailable."
    try:
        Base.metadata.create_all(bind=engine)
        return True, "Database tables verified/initialized successfully."
    except Exception as exc:
        return False, f"Failed to initialize tables: {exc}"


def _ensure_model_record(session, bundle_or_meta: dict[str, Any]) -> str:
    """Ensure model_version exists in `model_info` before inserting foreign-keyed predictions."""
    version = str(bundle_or_meta.get("model_version", "v_manual"))
    existing = session.query(ModelInfoRecord).filter_by(model_version=version).first()
    if existing:
        return version

    metrics = bundle_or_meta.get("metrics", {})
    record = ModelInfoRecord(
        model_version=version,
        model_name=str(bundle_or_meta.get("model_name", "Trained Model")),
        algorithm=str(bundle_or_meta.get("algorithm", "Unknown")),
        imbalance_strategy=str(bundle_or_meta.get("imbalance_strategy", "none")),
        accuracy=metrics.get("accuracy"),
        precision_score=metrics.get("precision"),
        recall_score=metrics.get("recall"),
        f1_score=metrics.get("f1_score"),
        roc_auc=metrics.get("roc_auc"),
        feature_count=len(bundle_or_meta.get("feature_columns", [])),
        training_rows=int(bundle_or_meta.get("train_rows", 0)),
        artifact_path=str(bundle_or_meta.get("artifact_path", "")),
        config_json=json.dumps(bundle_or_meta.get("config", {})),
        is_active=1,
    )
    session.query(ModelInfoRecord).update({"is_active": 0})
    session.add(record)
    session.flush()
    return version


def save_model_metadata_to_db(meta: dict[str, Any]) -> tuple[bool, str]:
    ok, msg = initialize_database_tables()
    if not ok:
        return False, msg
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable."
    try:
        with SessionLocal() as session:
            _ensure_model_record(session, meta)
            session.commit()
        return True, f"Model `{meta.get('model_version')}` registered in MySQL `model_info`."
    except Exception as exc:
        return False, f"Failed to save model metadata to MySQL: {exc}"


def upsert_customer_record(customer_data: dict[str, Any]) -> tuple[bool, str, Optional[int]]:
    """Create or update a customer record cleanly using parameterized ORM operations."""
    ok, msg = initialize_database_tables()
    if not ok:
        return False, msg, None
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable.", None

    code = str(
        customer_data.get("customerID")
        or customer_data.get("customer_code")
        or f"CUST-{uuid.uuid4().hex[:8].upper()}"
    ).strip()

    try:
        with SessionLocal() as session:
            rec = session.query(CustomerRecord).filter_by(customer_code=code).first()
            if rec is None:
                rec = CustomerRecord(customer_code=code)
                session.add(rec)
                action = "created"
            else:
                action = "updated"

            rec.gender = customer_data.get("gender")
            rec.senior_citizen = int(pd.to_numeric(customer_data.get("SeniorCitizen", 0), errors="coerce") or 0)
            rec.partner = customer_data.get("Partner")
            rec.dependents = customer_data.get("Dependents")
            rec.tenure = int(pd.to_numeric(customer_data.get("tenure", 0), errors="coerce") or 0)
            rec.phone_service = customer_data.get("PhoneService")
            rec.multiple_lines = customer_data.get("MultipleLines")
            rec.internet_service = customer_data.get("InternetService")
            rec.online_security = customer_data.get("OnlineSecurity")
            rec.online_backup = customer_data.get("OnlineBackup")
            rec.device_protection = customer_data.get("DeviceProtection")
            rec.tech_support = customer_data.get("TechSupport")
            rec.streaming_tv = customer_data.get("StreamingTV")
            rec.streaming_movies = customer_data.get("StreamingMovies")
            rec.contract = customer_data.get("Contract")
            rec.paperless_billing = customer_data.get("PaperlessBilling")
            rec.payment_method = customer_data.get("PaymentMethod")
            rec.monthly_charges = float(pd.to_numeric(customer_data.get("MonthlyCharges", 0.0), errors="coerce") or 0.0)
            rec.total_charges = float(pd.to_numeric(customer_data.get("TotalCharges", 0.0), errors="coerce") or 0.0)
            rec.actual_churn = customer_data.get("Churn") or customer_data.get("actual_churn")

            session.commit()
            session.refresh(rec)
            return True, f"Customer `{code}` {action} in MySQL.", int(rec.id)
    except Exception as exc:
        return False, f"Failed to save customer record: {exc}", None


def fetch_customers(limit: int = 200) -> tuple[bool, str, pd.DataFrame]:
    ok, msg = test_connection()
    if not ok:
        return False, msg, pd.DataFrame()
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable.", pd.DataFrame()
    try:
        with SessionLocal() as session:
            rows = (
                session.query(CustomerRecord)
                .order_by(desc(CustomerRecord.updated_at))
                .limit(limit)
                .all()
            )
            data = [
                {
                    "id": r.id,
                    "customer_code": r.customer_code,
                    "gender": r.gender,
                    "senior_citizen": r.senior_citizen,
                    "tenure": r.tenure,
                    "contract": r.contract,
                    "internet_service": r.internet_service,
                    "payment_method": r.payment_method,
                    "monthly_charges": float(r.monthly_charges or 0),
                    "total_charges": float(r.total_charges or 0),
                    "actual_churn": r.actual_churn,
                    "updated_at": r.updated_at,
                }
                for r in rows
            ]
            return True, "Loaded customers.", pd.DataFrame(data)
    except Exception as exc:
        return False, f"Could not query customers table: {exc}", pd.DataFrame()


def delete_customer_record(customer_code: str) -> tuple[bool, str]:
    ok, msg = test_connection()
    if not ok:
        return False, msg
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable."
    try:
        with SessionLocal() as session:
            rec = session.query(CustomerRecord).filter_by(customer_code=customer_code).first()
            if rec is None:
                return False, f"Customer `{customer_code}` was not found."
            session.delete(rec)
            session.commit()
        return True, f"Customer `{customer_code}` deleted."
    except Exception as exc:
        return False, f"Failed to delete customer `{customer_code}`: {exc}"


def save_individual_prediction_to_db(
    customer_data: dict[str, Any],
    prediction_output: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[bool, str]:
    ok, msg = initialize_database_tables()
    if not ok:
        return False, msg
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable."

    code = str(
        customer_data.get("customerID")
        or customer_data.get("customer_code")
        or f"IND-{uuid.uuid4().hex[:8].upper()}"
    ).strip()

    try:
        with SessionLocal() as session:
            model_ver = _ensure_model_record(session, bundle)

            # Upsert customer record
            cust = session.query(CustomerRecord).filter_by(customer_code=code).first()
            if cust is None:
                cust = CustomerRecord(customer_code=code)
                session.add(cust)
            cust.gender = customer_data.get("gender")
            cust.senior_citizen = int(customer_data.get("SeniorCitizen", 0) or 0)
            cust.partner = customer_data.get("Partner")
            cust.dependents = customer_data.get("Dependents")
            cust.tenure = int(customer_data.get("tenure", 0) or 0)
            cust.phone_service = customer_data.get("PhoneService")
            cust.internet_service = customer_data.get("InternetService")
            cust.contract = customer_data.get("Contract")
            cust.paperless_billing = customer_data.get("PaperlessBilling")
            cust.payment_method = customer_data.get("PaymentMethod")
            cust.monthly_charges = float(customer_data.get("MonthlyCharges", 0.0) or 0.0)
            cust.total_charges = float(customer_data.get("TotalCharges", 0.0) or 0.0)
            session.flush()

            risk = prediction_output["risk_category"]
            history = PredictionHistoryRecord(
                batch_id=f"IND-{uuid.uuid4().hex[:10].upper()}",
                prediction_mode="individual",
                model_version=model_ver,
                total_records=1,
                high_risk_count=1 if risk == "High Risk" else 0,
                medium_risk_count=1 if risk == "Medium Risk" else 0,
                low_risk_count=1 if risk == "Low Risk" else 0,
                predicted_churn_count=int(prediction_output["predicted_churn"]),
                source_filename="individual_form",
            )
            session.add(history)
            session.flush()

            top_factors = []
            shap_details = prediction_output.get("shap_details")
            if shap_details and "contributions_df" in shap_details:
                top_factors = shap_details["contributions_df"].head(5).to_dict(orient="records")

            rec_info = prediction_output.get("recommendation", {})
            result_row = PredictionResultRecord(
                history_id=history.id,
                customer_id=cust.id,
                customer_code=code,
                predicted_churn=int(prediction_output["predicted_churn"]),
                predicted_label=str(prediction_output["predicted_label"]),
                churn_probability=float(prediction_output["churn_probability"]),
                risk_category=risk,
                top_factors_json=json.dumps(top_factors),
                recommended_action=str(rec_info.get("recommended_action", ""))[:255],
                recommendation_priority=str(rec_info.get("priority", ""))[:30],
                model_version=model_ver,
            )
            session.add(result_row)
            session.commit()
        return True, f"Saved prediction for `{code}` to MySQL (Batch `{history.batch_id}`)."
    except Exception as exc:
        return False, f"Failed to save individual prediction to MySQL: {exc}"


def save_bulk_predictions_to_db(
    scored_df: pd.DataFrame,
    bundle: dict[str, Any],
    source_filename: str = "bulk_upload.csv",
) -> tuple[bool, str]:
    ok, msg = initialize_database_tables()
    if not ok:
        return False, msg
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable."

    try:
        with SessionLocal() as session:
            model_ver = _ensure_model_record(session, bundle)
            risk_counts = scored_df["risk_category"].value_counts().to_dict()
            batch_id = f"BULK-{uuid.uuid4().hex[:10].upper()}"

            history = PredictionHistoryRecord(
                batch_id=batch_id,
                prediction_mode="bulk",
                model_version=model_ver,
                total_records=int(len(scored_df)),
                high_risk_count=int(risk_counts.get("High Risk", 0)),
                medium_risk_count=int(risk_counts.get("Medium Risk", 0)),
                low_risk_count=int(risk_counts.get("Low Risk", 0)),
                predicted_churn_count=int((scored_df["predicted_churn"] == 1).sum()),
                source_filename=source_filename[:255],
            )
            session.add(history)
            session.flush()

            id_col = next(
                (c for c in ["customerID", "customer_id", "customer_code", "CustomerID"] if c in scored_df.columns),
                None,
            )

            result_objects = []
            for idx, row in scored_df.iterrows():
                code = str(row[id_col]).strip() if id_col else f"ROW-{idx + 1}"
                result_objects.append(
                    PredictionResultRecord(
                        history_id=history.id,
                        customer_code=code[:64],
                        predicted_churn=int(row["predicted_churn"]),
                        predicted_label=str(row["predicted_label"]),
                        churn_probability=float(row["churn_probability"]),
                        risk_category=str(row["risk_category"]),
                        recommended_action=str(row.get("recommended_action", ""))[:255],
                        recommendation_priority=str(row.get("retention_priority", ""))[:30],
                        model_version=model_ver,
                    )
                )

            session.bulk_save_objects(result_objects)
            session.commit()
        return True, f"Saved {len(scored_df)} bulk prediction records to MySQL (Batch `{batch_id}`)."
    except Exception as exc:
        return False, f"Failed to save bulk predictions to MySQL: {exc}"


def fetch_prediction_history(limit: int = 100) -> tuple[bool, str, pd.DataFrame]:
    ok, msg = test_connection()
    if not ok:
        return False, msg, pd.DataFrame()
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable.", pd.DataFrame()
    try:
        with SessionLocal() as session:
            rows = (
                session.query(PredictionHistoryRecord)
                .order_by(desc(PredictionHistoryRecord.created_at))
                .limit(limit)
                .all()
            )
            data = [
                {
                    "id": r.id,
                    "batch_id": r.batch_id,
                    "mode": r.prediction_mode,
                    "model_version": r.model_version,
                    "total_records": r.total_records,
                    "predicted_churn": r.predicted_churn_count,
                    "high_risk": r.high_risk_count,
                    "medium_risk": r.medium_risk_count,
                    "low_risk": r.low_risk_count,
                    "source_filename": r.source_filename,
                    "created_at": r.created_at,
                }
                for r in rows
            ]
            return True, "Loaded prediction history.", pd.DataFrame(data)
    except Exception as exc:
        return False, f"Could not query prediction history: {exc}", pd.DataFrame()


def fetch_prediction_results(
    history_id: Optional[int] = None,
    risk_filter: Optional[str] = None,
    search_customer: Optional[str] = None,
    limit: int = 500,
) -> tuple[bool, str, pd.DataFrame]:
    ok, msg = test_connection()
    if not ok:
        return False, msg, pd.DataFrame()
    SessionLocal = get_session_factory()
    if SessionLocal is None:
        return False, "Database session unavailable.", pd.DataFrame()
    try:
        with SessionLocal() as session:
            query = session.query(PredictionResultRecord)
            if history_id is not None:
                query = query.filter(PredictionResultRecord.history_id == history_id)
            if risk_filter and risk_filter != "All":
                query = query.filter(PredictionResultRecord.risk_category == risk_filter)
            if search_customer:
                query = query.filter(
                    func.lower(PredictionResultRecord.customer_code).contains(search_customer.strip().lower())
                )
            rows = query.order_by(desc(PredictionResultRecord.predicted_at)).limit(limit).all()
            data = [
                {
                    "id": r.id,
                    "history_id": r.history_id,
                    "customer_code": r.customer_code,
                    "predicted_label": r.predicted_label,
                    "churn_probability": float(r.churn_probability),
                    "risk_category": r.risk_category,
                    "recommendation_priority": r.recommendation_priority,
                    "recommended_action": r.recommended_action,
                    "model_version": r.model_version,
                    "predicted_at": r.predicted_at,
                }
                for r in rows
            ]
            return True, "Loaded prediction results.", pd.DataFrame(data)
    except Exception as exc:
        return False, f"Could not query prediction results: {exc}", pd.DataFrame()
