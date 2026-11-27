"""
Model Evaluation module: computes real test-set metrics, ROC/PR curves,
confusion matrices, classification reports, and interactive Plotly comparison charts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config.config import COLOR_PALETTE

METRIC_EXPLANATIONS = {
    "Accuracy": "Share of all predictions (churn + retained) that are correct. Can be misleading on imbalanced datasets.",
    "Precision": "Of customers predicted to churn, how many actually churned. High precision avoids wasted retention offers.",
    "Recall": "Of all customers who actually churned, how many the model caught. Crucial when missing a churning customer is costly.",
    "F1-Score": "Harmonic mean of Precision and Recall. Balances catching churners with avoiding excessive false alarms.",
    "ROC-AUC": "Probability that the model ranks a random churner higher in risk than a random retained customer (0.5 = random, 1.0 = perfect).",
    "PR-AUC": "Area under the Precision-Recall curve; especially informative when the churn class is the minority class.",
}


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics and curve arrays."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = np.asarray(y_pred).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    except ValueError:
        roc_auc = 0.0
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

    try:
        pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
        pr_prec, pr_rec, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    except ValueError:
        pr_auc = 0.0
        pr_prec, pr_rec = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=["Retained (0)", "Churned (1)"],
        output_dict=True,
        zero_division=0,
    )

    # Composite score emphasizing Recall, F1, and ROC-AUC rather than accuracy alone
    composite = 0.40 * f1 + 0.35 * rec + 0.25 * roc_auc

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "composite_score": round(composite, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": pr_prec.tolist(), "recall": pr_rec.tolist()},
    }


def build_comparison_table(results_by_model: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Create a tidy comparison DataFrame across all trained models."""
    rows = []
    for name, res in results_by_model.items():
        m = res.get("metrics", {})
        rows.append(
            {
                "Model": name,
                "Accuracy": m.get("accuracy", 0.0),
                "Precision": m.get("precision", 0.0),
                "Recall": m.get("recall", 0.0),
                "F1-Score": m.get("f1_score", 0.0),
                "ROC-AUC": m.get("roc_auc", 0.0),
                "PR-AUC": m.get("pr_auc", 0.0),
                "CV Mean (F1)": res.get("cv_score", 0.0),
                "Composite Score": m.get("composite_score", 0.0),
                "Training Time (s)": res.get("train_seconds", 0.0),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Composite Score", ascending=False).reset_index(drop=True)
    return df


def plot_model_comparison_bar(comparison_df: pd.DataFrame) -> go.Figure:
    """Plot side-by-side comparison of Precision, Recall, F1-Score, ROC-AUC, and Accuracy."""
    if comparison_df.empty:
        return go.Figure()
    metrics_cols = ["F1-Score", "Recall", "Precision", "ROC-AUC", "Accuracy"]
    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=[c for c in metrics_cols if c in comparison_df.columns],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            COLOR_PALETTE["primary"],
            COLOR_PALETTE["purple"],
            COLOR_PALETTE["indigo"],
            COLOR_PALETTE["retained"],
            COLOR_PALETTE["neutral"],
        ],
    )
    fig.update_layout(
        title="Model Performance Comparison (Test Set)",
        template="plotly_white",
        yaxis=dict(range=[0, 1.05], title="Score"),
        xaxis=dict(title="Algorithm"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=30, r=20, t=55, b=30),
    )
    return fig


def plot_confusion_matrix_heatmap(cm: list[list[int]], model_name: str) -> go.Figure:
    """Render an interactive confusion matrix heatmap."""
    z = np.array(cm)
    labels = ["Retained (0)", "Churned (1)"]
    text = [[f"{val:,}" for val in row] for row in z]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale=[[0, "#EFF6FF"], [0.5, "#93C5FD"], [1, "#1D4ED8"]],
            showscale=True,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_roc_curves(results_by_model: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot overlaid ROC curves for all evaluated models."""
    fig = go.Figure()
    for name, res in results_by_model.items():
        m = res.get("metrics", {})
        roc = m.get("roc_curve", {})
        fpr = roc.get("fpr", [])
        tpr = roc.get("tpr", [])
        auc_val = m.get("roc_auc", 0.0)
        if fpr and tpr:
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.3f})",
                    line=dict(width=2.2),
                )
            )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(dash="dash", color="#94A3B8", width=1.5),
        )
    )
    fig.update_layout(
        title="ROC Curves Across Trained Models",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall)",
        template="plotly_white",
        legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_pr_curves(results_by_model: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot overlaid Precision-Recall curves for all evaluated models."""
    fig = go.Figure()
    for name, res in results_by_model.items():
        m = res.get("metrics", {})
        pr = m.get("pr_curve", {})
        prec = pr.get("precision", [])
        rec = pr.get("recall", [])
        ap_val = m.get("pr_auc", 0.0)
        if prec and rec:
            fig.add_trace(
                go.Scatter(
                    x=rec,
                    y=prec,
                    mode="lines",
                    name=f"{name} (AP = {ap_val:.3f})",
                    line=dict(width=2.2),
                )
            )
    fig.update_layout(
        title="Precision-Recall Curves Across Trained Models",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_white",
        legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="left", x=0.02),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig
