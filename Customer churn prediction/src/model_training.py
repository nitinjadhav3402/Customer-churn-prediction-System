"""
Machine Learning Model Training, Cross-Validation, Hyperparameter Tuning,
Class Imbalance Handling, and Model Persistence using joblib.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config.config import MODELS_DIR, get_logger
from src.data_cleaning import detect_id_column, detect_target_column, normalize_target_values
from src.data_processing import build_preprocessing_pipeline, infer_feature_types
from src.model_evaluation import evaluate_binary_classifier

logger = get_logger(__name__)

# Optional dependencies handled gracefully
try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    IMBLEARN_AVAILABLE = True
except ImportError:
    SMOTE = None
    ImbPipeline = None
    IMBLEARN_AVAILABLE = False


AVAILABLE_ALGORITHMS = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "Support Vector Machine",
    "XGBoost",
]


def _make_estimator(
    algorithm: str,
    imbalance_strategy: str,
    pos_weight: float,
    random_state: int,
):
    use_class_weight = imbalance_strategy == "class_weight"

    if algorithm == "Logistic Regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if use_class_weight else None,
            random_state=random_state,
        )
    if algorithm == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced" if use_class_weight else None,
            random_state=random_state,
        )
    if algorithm == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced" if use_class_weight else None,
            n_jobs=-1,
            random_state=random_state,
        )
    if algorithm == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=11, weights="distance")
    if algorithm == "Support Vector Machine":
        return SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced" if use_class_weight else None,
            random_state=random_state,
        )
    if algorithm == "XGBoost":
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("XGBoost is not installed in the current environment.")
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight if use_class_weight else 1.0,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def _get_param_grid(algorithm: str) -> dict[str, list[Any]]:
    if algorithm == "Logistic Regression":
        return {"classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]}
    if algorithm == "Decision Tree":
        return {
            "classifier__max_depth": [4, 6, 8, 12, None],
            "classifier__min_samples_split": [2, 5, 10, 20],
            "classifier__min_samples_leaf": [1, 3, 5, 10],
        }
    if algorithm == "Random Forest":
        return {
            "classifier__n_estimators": [120, 200, 300],
            "classifier__max_depth": [6, 10, 14, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        }
    if algorithm == "K-Nearest Neighbors":
        return {
            "classifier__n_neighbors": [5, 7, 11, 15, 21],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        }
    if algorithm == "Support Vector Machine":
        return {
            "classifier__C": [0.25, 0.5, 1.0, 2.5, 5.0],
            "classifier__gamma": ["scale", "auto"],
        }
    if algorithm == "XGBoost":
        return {
            "classifier__n_estimators": [120, 200, 300],
            "classifier__max_depth": [3, 5, 7],
            "classifier__learning_rate": [0.03, 0.07, 0.12],
            "classifier__subsample": [0.75, 0.85, 1.0],
        }
    return {}


def _build_training_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    estimator: Any,
    imbalance_strategy: str,
    random_state: int,
):
    preprocessor = build_preprocessing_pipeline(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=True,
    )
    if imbalance_strategy == "smote":
        if not IMBLEARN_AVAILABLE:
            raise RuntimeError(
                "imbalanced-learn is not installed, so SMOTE inside pipeline is unavailable."
            )
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=random_state)),
                ("classifier", estimator),
            ]
        )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def prepare_training_data(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    id_col: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], str, Optional[str]]:
    """
    Validate and separate features (X) and binary target (y) from a cleaned/engineered DataFrame.
    """
    resolved_target = target_col or detect_target_column(df)
    if not resolved_target or resolved_target not in df.columns:
        raise ValueError("Target churn column not found. Please select the target column explicitly.")

    resolved_id = id_col or detect_id_column(df)
    y_norm = normalize_target_values(df[resolved_target])
    if not pd.api.types.is_numeric_dtype(y_norm):
        raise ValueError(
            f"Target column `{resolved_target}` could not be mapped to binary 0/1 values."
        )

    valid_mask = y_norm.notna()
    clean_df = df.loc[valid_mask].copy()
    y = y_norm.loc[valid_mask].astype(int)

    if y.nunique() < 2:
        raise ValueError("Target column must contain both churned (1) and retained (0) classes.")

    numeric_features, categorical_features = infer_feature_types(
        clean_df, target_col=resolved_target, id_col=resolved_id
    )
    feature_cols = numeric_features + categorical_features
    if not feature_cols:
        raise ValueError("No feature columns remaining after excluding ID and target columns.")

    X = clean_df[feature_cols].copy()
    return X, y, numeric_features, categorical_features, resolved_target, resolved_id


def select_best_model_name(
    results_by_model: dict[str, dict[str, Any]],
    selection_metric: str = "Composite (F1 + Recall + ROC-AUC)",
) -> str:
    """Select the winning model using business-relevant metrics (never accuracy alone by default)."""
    metric_key_map = {
        "Composite (F1 + Recall + ROC-AUC)": "composite_score",
        "F1-Score": "f1_score",
        "Recall": "recall",
        "ROC-AUC": "roc_auc",
        "PR-AUC": "pr_auc",
    }
    key = metric_key_map.get(selection_metric, "composite_score")
    best_name = max(
        results_by_model.keys(),
        key=lambda name: results_by_model[name]["metrics"].get(key, 0.0),
    )
    return best_name


def train_and_evaluate_models(
    df: pd.DataFrame,
    selected_algorithms: list[str],
    target_col: Optional[str] = None,
    id_col: Optional[str] = None,
    test_size: float = 0.20,
    cv_folds: int = 5,
    imbalance_strategy: str = "class_weight",
    tune_hyperparameters: bool = False,
    n_iter_search: int = 8,
    selection_metric: str = "Composite (F1 + Recall + ROC-AUC)",
    random_state: int = 42,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> dict[str, Any]:
    """
    Run stratified train-test split, cross-validation, optional hyperparameter tuning,
    and unified test-set evaluation across selected algorithms.
    """
    X, y, num_cols, cat_cols, resolved_target, resolved_id = prepare_training_data(
        df, target_col=target_col, id_col=id_col
    )

    # Stratified split keeping test set completely untouched during CV & tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

    # Ensure CV folds do not exceed minority class count in training set
    effective_folds = max(2, min(cv_folds, pos_count, neg_count))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)

    results_by_model: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []

    total_algos = len(selected_algorithms)
    for idx, algo in enumerate(selected_algorithms, start=1):
        if progress_callback:
            progress_callback(algo, idx, total_algos)

        if algo == "XGBoost" and not XGBOOST_AVAILABLE:
            warnings_list.append("Skipped XGBoost because the `xgboost` package is not installed.")
            continue

        effective_imbalance = imbalance_strategy
        if effective_imbalance == "smote" and not IMBLEARN_AVAILABLE:
            warnings_list.append(
                f"{algo}: `imbalanced-learn` unavailable; fell back to `class_weight`."
            )
            effective_imbalance = "class_weight"

        start_time = time.perf_counter()
        estimator = _make_estimator(
            algorithm=algo,
            imbalance_strategy=effective_imbalance,
            pos_weight=pos_weight,
            random_state=random_state,
        )
        pipeline = _build_training_pipeline(
            numeric_features=num_cols,
            categorical_features=cat_cols,
            estimator=estimator,
            imbalance_strategy=effective_imbalance,
            random_state=random_state,
        )

        best_params: dict[str, Any] = {}
        if tune_hyperparameters:
            param_grid = _get_param_grid(algo)
            if param_grid:
                n_candidates = 1
                for vals in param_grid.values():
                    n_candidates *= len(vals)
                search = RandomizedSearchCV(
                    estimator=pipeline,
                    param_distributions=param_grid,
                    n_iter=min(n_iter_search, n_candidates),
                    scoring="f1",
                    cv=cv,
                    n_jobs=-1,
                    random_state=random_state,
                    error_score="raise",
                )
                search.fit(X_train, y_train)
                fitted_pipeline = search.best_estimator_
                cv_score = float(search.best_score_)
                best_params = search.best_params_
            else:
                cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
                cv_score = float(np.mean(cv_scores))
                fitted_pipeline = pipeline.fit(X_train, y_train)
        else:
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
            cv_score = float(np.mean(cv_scores))
            fitted_pipeline = pipeline.fit(X_train, y_train)

        elapsed = round(time.perf_counter() - start_time, 2)

        y_pred = fitted_pipeline.predict(X_test)
        if hasattr(fitted_pipeline, "predict_proba"):
            y_prob = fitted_pipeline.predict_proba(X_test)[:, 1]
        elif hasattr(fitted_pipeline, "decision_function"):
            raw_scores = fitted_pipeline.decision_function(X_test)
            y_prob = 1.0 / (1.0 + np.exp(-raw_scores))
        else:
            y_prob = y_pred.astype(float)

        metrics = evaluate_binary_classifier(y_test.to_numpy(), y_pred, y_prob)

        results_by_model[algo] = {
            "algorithm": algo,
            "pipeline": fitted_pipeline,
            "metrics": metrics,
            "cv_score": round(cv_score, 4),
            "best_params": best_params,
            "train_seconds": elapsed,
            "imbalance_strategy": effective_imbalance,
        }

    if not results_by_model:
        raise RuntimeError("No models completed training successfully.")

    best_model_name = select_best_model_name(results_by_model, selection_metric=selection_metric)
    model_version = f"v{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    return {
        "model_version": model_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model_name": best_model_name,
        "selection_metric": selection_metric,
        "results_by_model": results_by_model,
        "warnings": warnings_list,
        "target_col": resolved_target,
        "id_col": resolved_id,
        "feature_columns": num_cols + cat_cols,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean() * 100), 2),
        "test_churn_rate": round(float(y_test.mean() * 100), 2),
        "X_train_sample": X_train.sample(min(len(X_train), 250), random_state=random_state),
        "X_test": X_test,
        "y_test": y_test,
        "config": {
            "test_size": test_size,
            "cv_folds": effective_folds,
            "imbalance_strategy": imbalance_strategy,
            "tune_hyperparameters": tune_hyperparameters,
            "random_state": random_state,
        },
    }


def save_model_bundle(
    training_session: dict[str, Any],
    model_name: Optional[str] = None,
    models_dir: Path = MODELS_DIR,
) -> tuple[Path, dict[str, Any]]:
    """
    Persist the selected model pipeline + metadata + background sample for SHAP using joblib.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    chosen_name = model_name or training_session["best_model_name"]
    model_entry = training_session["results_by_model"][chosen_name]
    version = training_session["model_version"]
    safe_algo = chosen_name.lower().replace(" ", "_")

    artifact_filename = f"churn_model_{safe_algo}_{version}.joblib"
    artifact_path = models_dir / artifact_filename

    bundle = {
        "model_version": version,
        "model_name": chosen_name,
        "algorithm": model_entry["algorithm"],
        "trained_at": training_session["trained_at"],
        "pipeline": model_entry["pipeline"],
        "metrics": model_entry["metrics"],
        "cv_score": model_entry["cv_score"],
        "best_params": model_entry["best_params"],
        "imbalance_strategy": model_entry["imbalance_strategy"],
        "target_col": training_session["target_col"],
        "feature_columns": training_session["feature_columns"],
        "numeric_features": training_session["numeric_features"],
        "categorical_features": training_session["categorical_features"],
        "train_rows": training_session["train_rows"],
        "test_rows": training_session["test_rows"],
        "config": training_session["config"],
        "is_sample_demo": bool(training_session.get("is_sample_demo", False)),
        "background_sample": training_session.get("X_train_sample"),
    }

    joblib.dump(bundle, artifact_path, compress=3)

    # Also store lightweight JSON metadata sidecar for inspection & active pointer
    meta = {
        "model_version": version,
        "model_name": chosen_name,
        "algorithm": model_entry["algorithm"],
        "trained_at": training_session["trained_at"],
        "artifact_filename": artifact_filename,
        "is_sample_demo": bool(training_session.get("is_sample_demo", False)),
        "metrics": {
            k: v
            for k, v in model_entry["metrics"].items()
            if k in {"accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "composite_score"}
        },
        "cv_score": model_entry["cv_score"],
        "feature_count": len(training_session["feature_columns"]),
        "train_rows": training_session["train_rows"],
        "imbalance_strategy": model_entry["imbalance_strategy"],
    }
    meta_path = models_dir / f"churn_model_{safe_algo}_{version}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Update active model pointer
    active_pointer = models_dir / "active_model.json"
    active_pointer.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return artifact_path, meta


def list_saved_models(models_dir: Path = MODELS_DIR) -> list[dict[str, Any]]:
    """List saved model metadata sidecars ordered newest first."""
    if not models_dir.exists():
        return []
    items = []
    for json_path in sorted(models_dir.glob("churn_model_*.json"), reverse=True):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            artifact_file = models_dir / data.get("artifact_filename", "")
            data["artifact_exists"] = artifact_file.exists()
            data["artifact_path"] = str(artifact_file)
            items.append(data)
        except Exception as exc:
            logger.warning("Skipping corrupted metadata file %s: %s", json_path.name, exc)
    return items


def load_model_bundle(
    artifact_path: Optional[Path | str] = None,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """
    Load a saved joblib model bundle safely, defaulting to `active_model.json`.
    Raises FileNotFoundError or RuntimeError on missing/corrupted artifacts.
    """
    if artifact_path is None:
        pointer = models_dir / "active_model.json"
        if pointer.exists():
            try:
                meta = json.loads(pointer.read_text(encoding="utf-8"))
                candidate = models_dir / meta["artifact_filename"]
                if candidate.exists():
                    artifact_path = candidate
            except Exception as exc:
                logger.warning("Could not parse active_model.json: %s", exc)

        if artifact_path is None:
            saved = [m for m in list_saved_models(models_dir) if m.get("artifact_exists")]
            if saved:
                artifact_path = Path(saved[0]["artifact_path"])

    if artifact_path is None:
        raise FileNotFoundError(
            "No trained model artifact found in `models/`. Please train and save a model first."
        )

    path_obj = Path(artifact_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Model artifact does not exist: {path_obj}")

    try:
        bundle = joblib.load(path_obj)
    except Exception as exc:
        raise RuntimeError(f"Model file `{path_obj.name}` appears corrupted or incompatible: {exc}") from exc

    if not isinstance(bundle, dict) or "pipeline" not in bundle or "feature_columns" not in bundle:
        raise RuntimeError(f"Model file `{path_obj.name}` is missing required pipeline metadata.")

    return bundle
