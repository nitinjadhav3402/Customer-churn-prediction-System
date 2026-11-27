"""
Exploratory Data Analysis (EDA) computations and interactive Plotly visualizations.
Supports filtering and clearly distinguishes observed revenue from churn-associated revenue.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config.config import COLOR_PALETTE
from src.data_cleaning import normalize_target_values


def prepare_eda_dataframe(df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
    """Return a clean copy with standardized binary `_churn_flag` and readable `_churn_label`."""
    eda_df = df.copy()
    if target_col and target_col in eda_df.columns:
        norm = normalize_target_values(eda_df[target_col])
        if pd.api.types.is_numeric_dtype(norm):
            eda_df["_churn_flag"] = pd.to_numeric(norm, errors="coerce")
            eda_df["_churn_label"] = eda_df["_churn_flag"].map({1: "Churned", 0: "Retained"}).fillna("Unknown")
        else:
            eda_df["_churn_label"] = eda_df[target_col].astype(str)
            eda_df["_churn_flag"] = np.where(
                eda_df["_churn_label"].str.lower().isin(["yes", "1", "true", "churn", "churned"]),
                1,
                0,
            )
    else:
        eda_df["_churn_flag"] = np.nan
        eda_df["_churn_label"] = "No Target Column"
    return eda_df


def compute_eda_kpis(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """Compute customer, churn, and observed revenue KPIs from the dataset."""
    eda_df = prepare_eda_dataframe(df, target_col=target_col)
    total_customers = int(len(eda_df))

    has_target = target_col is not None and target_col in eda_df.columns and eda_df["_churn_flag"].notna().any()
    if has_target:
        churned_customers = int((eda_df["_churn_flag"] == 1).sum())
        retained_customers = int((eda_df["_churn_flag"] == 0).sum())
        churn_rate = round((churned_customers / total_customers) * 100, 2) if total_customers else 0.0
        retention_rate = round(100.0 - churn_rate, 2) if total_customers else 0.0
    else:
        churned_customers = 0
        retained_customers = 0
        churn_rate = 0.0
        retention_rate = 0.0

    avg_monthly = (
        float(pd.to_numeric(eda_df["MonthlyCharges"], errors="coerce").mean())
        if "MonthlyCharges" in eda_df.columns and total_customers
        else 0.0
    )
    monthly_revenue = (
        float(pd.to_numeric(eda_df["MonthlyCharges"], errors="coerce").sum())
        if "MonthlyCharges" in eda_df.columns and total_customers
        else 0.0
    )
    churned_monthly_revenue = (
        float(
            pd.to_numeric(
                eda_df.loc[eda_df["_churn_flag"] == 1, "MonthlyCharges"], errors="coerce"
            ).sum()
        )
        if has_target and "MonthlyCharges" in eda_df.columns
        else 0.0
    )
    total_historical_revenue = (
        float(pd.to_numeric(eda_df["TotalCharges"], errors="coerce").sum())
        if "TotalCharges" in eda_df.columns and total_customers
        else 0.0
    )

    return {
        "has_target": has_target,
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "retained_customers": retained_customers,
        "churn_rate_pct": churn_rate,
        "retention_rate_pct": retention_rate,
        "avg_monthly_charges": round(avg_monthly, 2),
        "monthly_revenue": round(monthly_revenue, 2),
        "churned_monthly_revenue": round(churned_monthly_revenue, 2),
        "total_historical_revenue": round(total_historical_revenue, 2),
    }


def _apply_plotly_theme(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#334155"),
        margin=dict(l=30, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_churn_donut(eda_df: pd.DataFrame) -> go.Figure:
    counts = eda_df["_churn_label"].value_counts().reset_index()
    counts.columns = ["Status", "Customers"]
    fig = px.pie(
        counts,
        names="Status",
        values="Customers",
        hole=0.55,
        color="Status",
        color_discrete_map={
            "Retained": COLOR_PALETTE["retained"],
            "Churned": COLOR_PALETTE["churned"],
        },
    )
    fig.update_traces(textinfo="percent+label", hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>")
    return _apply_plotly_theme(fig, "Overall Churn vs. Retention Distribution")


def plot_categorical_churn_rate(eda_df: pd.DataFrame, column: str, title: Optional[str] = None) -> go.Figure:
    if column not in eda_df.columns:
        return go.Figure()
    grouped = (
        eda_df.groupby(column, dropna=False)
        .agg(
            Total=("_churn_flag", "count"),
            Churned=("_churn_flag", lambda s: int((s == 1).sum())),
        )
        .reset_index()
    )
    grouped["Churn Rate (%)"] = np.where(
        grouped["Total"] > 0, (grouped["Churned"] / grouped["Total"]) * 100.0, 0.0
    ).round(2)
    grouped["Retained"] = grouped["Total"] - grouped["Churned"]

    melted = grouped.melt(
        id_vars=[column, "Total", "Churn Rate (%)"],
        value_vars=["Retained", "Churned"],
        var_name="Status",
        value_name="Customers",
    )
    fig = px.bar(
        melted,
        x=column,
        y="Customers",
        color="Status",
        barmode="group",
        custom_data=["Total", "Churn Rate (%)"],
        color_discrete_map={
            "Retained": COLOR_PALETTE["primary"],
            "Churned": COLOR_PALETTE["churned"],
        },
    )
    fig.update_traces(
        hovertemplate=(
            f"<b>{column}</b>: %{{x}}<br>"
            "Status: %{fullData.name}<br>"
            "Customers: %{y:,}<br>"
            "Segment Total: %{customdata[0]:,}<br>"
            "Segment Churn Rate: %{customdata[1]:.2f}%<extra></extra>"
        )
    )
    fig.update_xaxes(title=column)
    fig.update_yaxes(title="Customer Count")
    return _apply_plotly_theme(fig, title or f"Churn Breakdown by {column}")


def plot_churn_rate_bar(eda_df: pd.DataFrame, column: str, title: Optional[str] = None) -> go.Figure:
    if column not in eda_df.columns:
        return go.Figure()
    grouped = (
        eda_df.groupby(column, dropna=False)
        .agg(
            Customers=("_churn_flag", "count"),
            Churn_Rate=("_churn_flag", lambda s: float((s == 1).mean() * 100.0) if len(s) else 0.0),
        )
        .reset_index()
        .sort_values("Churn_Rate", ascending=False)
    )
    grouped["Churn_Rate"] = grouped["Churn_Rate"].round(2)
    fig = px.bar(
        grouped,
        x=column,
        y="Churn_Rate",
        text="Churn_Rate",
        color="Churn_Rate",
        color_continuous_scale=["#93C5FD", "#2563EB", "#7C3AED", "#DC2626"],
        hover_data={"Customers": ":,"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_yaxes(title="Churn Rate (%)", range=[0, min(105, max(grouped["Churn_Rate"].max() * 1.2, 10))])
    fig.update_xaxes(title=column)
    return _apply_plotly_theme(fig, title or f"Churn Rate (%) by {column}")


def plot_numeric_distribution(
    eda_df: pd.DataFrame, column: str, chart_type: str = "histogram", title: Optional[str] = None
) -> go.Figure:
    if column not in eda_df.columns:
        return go.Figure()
    plot_df = eda_df[[column, "_churn_label"]].dropna()
    if chart_type == "box":
        fig = px.box(
            plot_df,
            x="_churn_label",
            y=column,
            color="_churn_label",
            color_discrete_map={
                "Retained": COLOR_PALETTE["primary"],
                "Churned": COLOR_PALETTE["churned"],
            },
        )
        fig.update_xaxes(title="Customer Status")
        fig.update_yaxes(title=column)
    else:
        fig = px.histogram(
            plot_df,
            x=column,
            color="_churn_label",
            barmode="overlay",
            nbins=30,
            opacity=0.72,
            color_discrete_map={
                "Retained": COLOR_PALETTE["primary"],
                "Churned": COLOR_PALETTE["churned"],
            },
        )
        fig.update_xaxes(title=column)
        fig.update_yaxes(title="Customer Count")
    return _apply_plotly_theme(fig, title or f"{column} Distribution by Churn Status")


def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Numerical Feature Correlation Matrix") -> go.Figure:
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return go.Figure()
    corr = num_df.corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    return _apply_plotly_theme(fig, title)


def plot_scatter_tenure_charges(eda_df: pd.DataFrame) -> go.Figure:
    if "tenure" not in eda_df.columns or "MonthlyCharges" not in eda_df.columns:
        return go.Figure()
    sample_df = eda_df.sample(min(len(eda_df), 2000), random_state=42) if len(eda_df) > 2000 else eda_df
    fig = px.scatter(
        sample_df,
        x="tenure",
        y="MonthlyCharges",
        color="_churn_label",
        opacity=0.68,
        color_discrete_map={
            "Retained": COLOR_PALETTE["primary"],
            "Churned": COLOR_PALETTE["churned"],
        },
        hover_data=[c for c in ["Contract", "InternetService", "TotalCharges"] if c in sample_df.columns],
    )
    fig.update_xaxes(title="Tenure (Months)")
    fig.update_yaxes(title="Monthly Charges ($)")
    return _apply_plotly_theme(fig, "Tenure vs. Monthly Charges by Churn Status")


def plot_revenue_comparison(eda_df: pd.DataFrame) -> go.Figure:
    if "MonthlyCharges" not in eda_df.columns:
        return go.Figure()
    grouped = (
        eda_df.groupby("_churn_label", dropna=False)
        .agg(
            Customers=("MonthlyCharges", "count"),
            Total_Monthly_Revenue=("MonthlyCharges", "sum"),
            Avg_Monthly_Charges=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    grouped["Total_Monthly_Revenue"] = grouped["Total_Monthly_Revenue"].round(2)
    grouped["Avg_Monthly_Charges"] = grouped["Avg_Monthly_Charges"].round(2)
    fig = px.bar(
        grouped,
        x="_churn_label",
        y="Total_Monthly_Revenue",
        color="_churn_label",
        text="Total_Monthly_Revenue",
        hover_data=["Customers", "Avg_Monthly_Charges"],
        color_discrete_map={
            "Retained": COLOR_PALETTE["retained"],
            "Churned": COLOR_PALETTE["churned"],
        },
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_xaxes(title="Customer Status")
    fig.update_yaxes(title="Observed Monthly Revenue ($)")
    return _apply_plotly_theme(fig, "Observed Monthly Revenue: Retained vs. Churned Customers")
