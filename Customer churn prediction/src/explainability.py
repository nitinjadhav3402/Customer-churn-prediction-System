"""
Explainable AI (XAI) module powered by SHAP.
Handles Tree, Linear, and Kernel/Permutation explainers gracefully across all 6 algorithms,
maps encoded features back to original customer attributes, and translates results into
clear business language (always clarifying that attribution != causation).
"""

from __future__ import annotations

from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config.config import COLOR_PALETTE, get_logger

logger = get_logger(__name__)

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False


def _extract_preprocessor_and_estimator(pipeline: Any):
    """Retrieve the fitted ColumnTransformer and final classifier from Pipeline or ImbPipeline."""
    if hasattr(pipeline, "named_steps"):
        preprocessor = pipeline.named_steps.get("preprocessor")
        estimator = pipeline.named_steps.get("classifier")
        return preprocessor, estimator
    return None, pipeline


def _clean_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output names (num__tenure, cat__Contract_Month-to-month) into readable text."""
    name = str(raw_name)
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


def _map_to_base_feature(transformed_name: str, original_features: list[str]) -> str:
    """Map an encoded feature name back to its source column for aggregated importance."""
    cleaned = _clean_feature_name(transformed_name)
    # Match longest original feature prefix first to avoid partial overlap
    for orig in sorted(original_features, key=len, reverse=True):
        if cleaned == orig or cleaned.startswith(f"{orig}_"):
            return orig
    return cleaned


def _normalize_shap_array(shap_vals: Any) -> np.ndarray:
    """
    Normalize SHAP return structures across versions & binary classifiers
    into a 2D array of shape (n_samples, n_features) for the positive churn class (1).
    """
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
    else:
        arr = np.asarray(getattr(shap_vals, "values", shap_vals))

    if arr.ndim == 3:
        # (n_samples, n_features, 2) -> take class 1
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr.astype(float)


def compute_shap_explanations(
    bundle: dict[str, Any],
    X_explain: pd.DataFrame,
    max_samples: int = 150,
) -> dict[str, Any]:
    """
    Compute global and row-level SHAP values for the supplied model bundle and input rows.
    Handles unsupported/slow model types safely with fallback & clear diagnostics.
    """
    if not SHAP_AVAILABLE:
        raise RuntimeError(
            "The `shap` package is not installed. Install `shap` in your environment to enable Explainable AI."
        )

    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_columns"]
    preprocessor, estimator = _extract_preprocessor_and_estimator(pipeline)

    if preprocessor is None:
        raise RuntimeError("Loaded model does not contain a standard preprocessing step for SHAP.")

    X_eval = X_explain[feature_cols].copy()
    if len(X_eval) > max_samples:
        X_eval = X_eval.sample(max_samples, random_state=42).reset_index(drop=True)
    else:
        X_eval = X_eval.reset_index(drop=True)

    X_trans = preprocessor.transform(X_eval)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_trans = np.asarray(X_trans, dtype=float)

    try:
        raw_names = list(preprocessor.get_feature_names_out())
    except Exception:
        raw_names = [f"feature_{i}" for i in range(X_trans.shape[1])]
    clean_names = [_clean_feature_name(n) for n in raw_names]

    bg_df = bundle.get("background_sample")
    if bg_df is not None and not bg_df.empty:
        bg_subset = bg_df[feature_cols].sample(min(len(bg_df), 60), random_state=42)
        bg_trans = preprocessor.transform(bg_subset)
        if hasattr(bg_trans, "toarray"):
            bg_trans = bg_trans.toarray()
        bg_trans = np.asarray(bg_trans, dtype=float)
    else:
        bg_trans = X_trans[: min(50, len(X_trans))]

    algo_name = bundle.get("algorithm", type(estimator).__name__)
    explainer_type = "KernelExplainer"

    try:
        est_cls = type(estimator).__name__
        if est_cls in {"RandomForestClassifier", "DecisionTreeClassifier", "XGBClassifier"}:
            explainer = shap.TreeExplainer(estimator)
            raw_shap = explainer.shap_values(X_trans)
            shap_matrix = _normalize_shap_array(raw_shap)
            expected_val = getattr(explainer, "expected_value", 0.0)
            if isinstance(expected_val, (list, np.ndarray)):
                base_value = float(np.asarray(expected_val).ravel()[-1])
            else:
                base_value = float(expected_val)
            explainer_type = "TreeExplainer"

        elif est_cls in {"LogisticRegression"}:
            explainer = shap.LinearExplainer(estimator, bg_trans)
            raw_shap = explainer.shap_values(X_trans)
            shap_matrix = _normalize_shap_array(raw_shap)
            expected_val = getattr(explainer, "expected_value", 0.0)
            base_value = float(np.asarray(expected_val).ravel()[-1]) if isinstance(expected_val, (list, np.ndarray)) else float(expected_val)
            explainer_type = "LinearExplainer"

        else:
            # KernelExplainer for KNN / SVC using compact k-means or subsample background
            bg_compact = bg_trans[: min(25, len(bg_trans))]
            # Limit rows for KernelExplainer latency
            if len(X_trans) > 40:
                X_eval = X_eval.iloc[:40].reset_index(drop=True)
                X_trans = X_trans[:40]
            explainer = shap.KernelExplainer(lambda d: estimator.predict_proba(d)[:, 1], bg_compact)
            raw_shap = explainer.shap_values(X_trans, nsamples=80, silent=True)
            shap_matrix = _normalize_shap_array(raw_shap)
            base_value = float(np.asarray(explainer.expected_value).ravel()[-1])
            explainer_type = "KernelExplainer (model-agnostic approximation)"
    except Exception as exc:
        raise RuntimeError(f"SHAP computation failed for {algo_name}: {exc}") from exc

    # Global importance (encoded features)
    mean_abs_encoded = np.abs(shap_matrix).mean(axis=0)
    encoded_importance = (
        pd.DataFrame({"Feature": clean_names, "Mean |SHAP|": mean_abs_encoded})
        .sort_values("Mean |SHAP|", ascending=False)
        .reset_index(drop=True)
    )

    # Aggregated original feature importance (sums |SHAP| across one-hot columns per feature)
    base_map = [_map_to_base_feature(n, feature_cols) for n in raw_names]
    agg_rows = {}
    for col_idx, base_col in enumerate(base_map):
        agg_rows.setdefault(base_col, []).append(shap_matrix[:, col_idx])

    agg_importance_list = []
    for base_col, cols_arrays in agg_rows.items():
        # Sum signed SHAP contributions across one-hot levels for each sample, then take mean abs
        summed = np.sum(np.vstack(cols_arrays), axis=0)
        agg_importance_list.append(
            {"Original Feature": base_col, "Mean |SHAP|": float(np.abs(summed).mean())}
        )
    grouped_importance = (
        pd.DataFrame(agg_importance_list)
        .sort_values("Mean |SHAP|", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "explainer_type": explainer_type,
        "algorithm": algo_name,
        "shap_matrix": shap_matrix,
        "base_value": base_value,
        "X_eval": X_eval,
        "X_trans": X_trans,
        "feature_names": clean_names,
        "raw_feature_names": raw_names,
        "encoded_importance": encoded_importance,
        "grouped_importance": grouped_importance,
    }


def explain_single_instance(
    bundle: dict[str, Any],
    single_row_df: pd.DataFrame,
    top_n: int = 8,
) -> dict[str, Any]:
    """
    Compute row-level SHAP attributions for a single customer and return
    positive/negative churn drivers in plain business language.
    """
    shap_res = compute_shap_explanations(bundle, single_row_df.iloc[[0]], max_samples=1)
    row_shap = shap_res["shap_matrix"][0]
    raw_names = shap_res["raw_feature_names"]
    feature_cols = bundle["feature_columns"]

    # Aggregate back to original customer attributes so explanation is intuitive to business users
    agg_shap: dict[str, float] = {}
    for idx, raw_name in enumerate(raw_names):
        base_feat = _map_to_base_feature(raw_name, feature_cols)
        agg_shap[base_feat] = agg_shap.get(base_feat, 0.0) + float(row_shap[idx])

    records = []
    row_vals = single_row_df.iloc[0].to_dict()
    for feat, contrib in agg_shap.items():
        val = row_vals.get(feat, "")
        direction = "Increases Churn Risk" if contrib > 0 else "Decreases Churn Risk"
        records.append(
            {
                "Feature": feat,
                "Customer Value": str(val),
                "SHAP Contribution": round(contrib, 4),
                "Abs Impact": abs(contrib),
                "Direction": direction,
            }
        )

    contrib_df = (
        pd.DataFrame(records)
        .sort_values("Abs Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    inc = contrib_df[contrib_df["SHAP Contribution"] > 0]
    dec = contrib_df[contrib_df["SHAP Contribution"] < 0]

    summary_lines = []
    if not inc.empty:
        top_pos = ", ".join(f"{r['Feature']} ({r['Customer Value']})" for _, r in inc.head(3).iterrows())
        summary_lines.append(f"Primary factors pushing churn probability higher: {top_pos}.")
    if not dec.empty:
        top_neg = ", ".join(f"{r['Feature']} ({r['Customer Value']})" for _, r in dec.head(3).iterrows())
        summary_lines.append(f"Primary protective factors lowering churn probability: {top_neg}.")

    return {
        "explainer_type": shap_res["explainer_type"],
        "contributions_df": contrib_df,
        "summary_text": " ".join(summary_lines) or "No dominant feature shifts detected for this profile.",
        "encoded_shap": shap_res,
    }


def plot_global_shap_bar(importance_df: pd.DataFrame, feature_col: str = "Original Feature", top_n: int = 15) -> go.Figure:
    """Interactive Plotly bar chart of global mean |SHAP| feature importance."""
    top_df = importance_df.head(top_n).sort_values("Mean |SHAP|", ascending=True)
    fig = px.bar(
        top_df,
        x="Mean |SHAP|",
        y=feature_col,
        orientation="h",
        color="Mean |SHAP|",
        color_continuous_scale=["#93C5FD", "#2563EB", "#7C3AED"],
    )
    fig.update_layout(
        title=f"Global Feature Importance (Top {min(top_n, len(top_df))} Features by Mean |SHAP|)",
        template="plotly_white",
        xaxis_title="Mean |SHAP Value| (Average Impact on Model Output)",
        yaxis_title="Feature",
        coloraxis_showscale=False,
        margin=dict(l=30, r=20, t=50, b=30),
    )
    return fig


def plot_shap_summary_matplotlib(shap_res: dict[str, Any], max_display: int = 15):
    """Render a classic SHAP beeswarm summary figure using matplotlib."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plt.sca(ax)
    shap.summary_plot(
        shap_res["shap_matrix"],
        features=shap_res["X_trans"],
        feature_names=shap_res["feature_names"],
        max_display=max_display,
        show=False,
    )
    plt.title(f"SHAP Summary Beeswarm — {shap_res['algorithm']}", fontsize=12, pad=10)
    plt.tight_layout()
    return fig


def plot_individual_shap_contributions(contrib_df: pd.DataFrame) -> go.Figure:
    """Horizontal diverging bar chart showing positive vs negative feature contributions for a customer."""
    plot_df = contrib_df.sort_values("SHAP Contribution", ascending=True)
    colors = [
        COLOR_PALETTE["high_risk"] if val > 0 else COLOR_PALETTE["low_risk"]
        for val in plot_df["SHAP Contribution"]
    ]
    labels = [f"{r['Feature']} = {r['Customer Value']}" for _, r in plot_df.iterrows()]
    fig = go.Figure(
        go.Bar(
            x=plot_df["SHAP Contribution"],
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>SHAP Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#64748B")
    fig.update_layout(
        title="Individual Customer Feature Contributions (Red = Increases Risk, Green = Decreases Risk)",
        xaxis_title="SHAP Contribution to Churn Log-Odds / Probability",
        yaxis_title="Customer Attribute",
        template="plotly_white",
        margin=dict(l=30, r=20, t=50, b=30),
    )
    return fig
