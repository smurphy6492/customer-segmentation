"""Plotly chart builders for segmentation and churn analysis."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Color palette
SEGMENT_COLORS = [
    "#2563eb",  # blue - Champions
    "#7c3aed",  # violet - Loyal
    "#059669",  # emerald - Potential Loyalists
    "#d97706",  # amber - At Risk
    "#dc2626",  # red - Hibernating
    "#6b7280",  # gray - Lost
]

MODEL_COLORS = {
    "Logistic Regression": "#2563eb",
    "Random Forest": "#059669",
}

LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Inter, system-ui, sans-serif", size=12),
    margin=dict(l=60, r=30, t=50, b=50),
)


def chart_rfm_distributions(rfm: pd.DataFrame) -> go.Figure:
    """Histograms showing R, F, M, T distributions."""
    has_tenure = "Tenure" in rfm.columns
    n_cols = 4 if has_tenure else 3
    titles = ["Recency (days)", "Frequency (orders)", "Monetary ($)"]
    if has_tenure:
        titles.append("Tenure (days)")

    fig = make_subplots(rows=1, cols=n_cols, subplot_titles=titles)

    fig.add_trace(
        go.Histogram(
            x=rfm["Recency"],
            nbinsx=50,
            marker_color="#2563eb",
            name="Recency",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=rfm["Frequency"],
            nbinsx=50,
            marker_color="#7c3aed",
            name="Frequency",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=rfm["Monetary"],
            nbinsx=50,
            marker_color="#059669",
            name="Monetary",
            showlegend=False,
        ),
        row=1,
        col=3,
    )
    if has_tenure:
        fig.add_trace(
            go.Histogram(
                x=rfm["Tenure"],
                nbinsx=50,
                marker_color="#d97706",
                name="Tenure",
                showlegend=False,
            ),
            row=1,
            col=4,
        )

    fig.update_layout(title="RFMT Feature Distributions", height=350, **LAYOUT_DEFAULTS)
    return fig


def chart_elbow(k_values: list[int], inertias: list[float], chosen_k: int) -> go.Figure:
    """Elbow plot: inertia vs K with annotation at chosen K."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode="lines+markers",
            marker=dict(size=8),
            line=dict(color="#2563eb"),
        )
    )
    fig.add_vline(
        x=chosen_k,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"K={chosen_k}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Elbow Method Ã¢â‚¬â€ Inertia vs. K",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Inertia",
        height=400,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_silhouette(
    k_values: list[int], silhouettes: list[float], chosen_k: int
) -> go.Figure:
    """Silhouette score vs K."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=silhouettes,
            mode="lines+markers",
            marker=dict(size=8),
            line=dict(color="#7c3aed"),
        )
    )
    fig.add_vline(
        x=chosen_k,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"K={chosen_k}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Silhouette Score vs. K",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Silhouette Score",
        height=400,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_pca_scatter(
    pca_data: np.ndarray, labels: np.ndarray, name_mapping: dict[int, str]
) -> go.Figure:
    """2D PCA scatter colored by cluster."""
    fig = go.Figure()
    unique_labels = sorted(set(labels))
    for i, label in enumerate(unique_labels):
        mask = labels == label
        color = SEGMENT_COLORS[i % len(SEGMENT_COLORS)]
        name = name_mapping.get(label, f"Cluster {label}")
        fig.add_trace(
            go.Scatter(
                x=pca_data[mask, 0],
                y=pca_data[mask, 1],
                mode="markers",
                marker=dict(size=4, color=color, opacity=0.6),
                name=name,
            )
        )
    fig.update_layout(
        title="Customer Segments (PCA 2D Projection)",
        xaxis_title="PC1",
        yaxis_title="PC2",
        height=500,
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_dendrogram(Z: np.ndarray) -> go.Figure:
    """Truncated dendrogram from hierarchical clustering."""
    from scipy.cluster.hierarchy import dendrogram as scipy_dendro

    # Compute dendrogram data
    dendro = scipy_dendro(Z, truncate_mode="lastp", p=30, no_plot=True)

    fig = go.Figure()
    for x_coords, y_coords in zip(dendro["icoord"], dendro["dcoord"], strict=True):
        fig.add_trace(
            go.Scatter(
                x=x_coords,
                y=y_coords,
                mode="lines",
                line=dict(color="#2563eb", width=1),
                showlegend=False,
            )
        )
    fig.update_layout(
        title="Hierarchical Clustering Dendrogram (Ward Linkage)",
        xaxis_title="Cluster Size",
        yaxis_title="Distance",
        height=400,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_radar(profile: pd.DataFrame) -> go.Figure:
    """Radar/spider chart showing normalized R, F, M, T per segment."""
    fig = go.Figure()

    has_tenure = "Tenure_Mean" in profile.columns

    # Normalize to 0-1 for radar (invert Recency so lower = better = outer)
    def _norm(series: pd.Series, invert: bool = False) -> pd.Series:
        span = series.max() - series.min() + 1e-10
        normed = (series - series.min()) / span
        result: pd.Series = 1 - normed if invert else normed
        return result

    r_norm = _norm(profile["Recency_Mean"], invert=True)
    f_norm = _norm(profile["Frequency_Mean"])
    m_norm = _norm(profile["Monetary_Mean"])

    categories = ["Recency<br>(recent=outer)", "Frequency", "Monetary"]
    if has_tenure:
        t_norm = _norm(profile["Tenure_Mean"])
        categories.append("Tenure")

    for i, (_, row) in enumerate(profile.iterrows()):
        idx = list(profile.index).index(_)
        values = [r_norm.iloc[idx], f_norm.iloc[idx], m_norm.iloc[idx]]
        if has_tenure:
            values.append(t_norm.iloc[idx])
        values.append(values[0])  # Close the polygon

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=categories + [categories[0]],
                fill="toself",
                name=row["Name"],
                line=dict(color=SEGMENT_COLORS[i % len(SEGMENT_COLORS)]),
                opacity=0.6,
            )
        )

    fig.update_layout(
        title="Segment Profiles (Radar)",
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=500,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_segment_bars(profile: pd.DataFrame) -> go.Figure:
    """Side-by-side bars: segment size and revenue share."""
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Customer Count", "Revenue Share"]
    )

    colors = [SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i in range(len(profile))]

    fig.add_trace(
        go.Bar(
            x=profile["Name"],
            y=profile["Size"],
            marker_color=colors,
            showlegend=False,
            text=profile["Size"].apply(lambda x: f"{x:,}"),
            textposition="auto",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=profile["Name"],
            y=profile["Revenue_Share"],
            marker_color=colors,
            showlegend=False,
            text=profile["Revenue_Share"].apply(lambda x: f"{x:.1%}"),
            textposition="auto",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Segment Size & Revenue Contribution", height=400, **LAYOUT_DEFAULTS
    )
    fig.update_yaxes(title_text="Customers", row=1, col=1)
    fig.update_yaxes(title_text="% of Total Revenue", row=1, col=2)
    return fig


def chart_interpurchase_distribution(intervals: "pd.Series") -> go.Figure:
    """Histogram of inter-purchase intervals with percentile markers."""

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=intervals,
            nbinsx=80,
            marker_color="#2563eb",
            name="Inter-purchase gap",
        )
    )

    # Add percentile lines
    for p, color, dash in [
        (50, "#10b981", "solid"),
        (75, "#f59e0b", "dash"),
        (90, "#ef4444", "dash"),
        (95, "#ef4444", "dot"),
    ]:
        val = intervals.quantile(p / 100)
        fig.add_vline(
            x=val,
            line_dash=dash,
            line_color=color,
            line_width=2,
            annotation_text=f"P{p}: {val:.0f}d",
            annotation_position="top right",
            annotation_font_color=color,
        )

    fig.update_layout(
        title="Inter-Purchase Interval Distribution",
        xaxis_title="Days Between Consecutive Orders",
        yaxis_title="Count",
        height=400,
        showlegend=False,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_retention_curve(
    retention: "pd.DataFrame", chosen_threshold: int
) -> go.Figure:
    """Retention curve: P(return) vs days inactive, with threshold marker."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=retention["days_inactive"],
            y=retention["return_rate"],
            mode="lines",
            line=dict(color="#2563eb", width=2.5),
            name="Return probability",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.1)",
        )
    )

    # Threshold line
    fig.add_vline(
        x=chosen_threshold,
        line_dash="dash",
        line_color="#ef4444",
        line_width=2,
        annotation_text=f"Churn threshold: {chosen_threshold}d",
        annotation_position="top right",
        annotation_font_color="#ef4444",
    )

    # Reference lines at key return rates
    for rate, label in [(0.25, "25% return"), (0.10, "10% return")]:
        fig.add_hline(
            y=rate,
            line_dash="dot",
            line_color="#6b7280",
            line_width=1,
            annotation_text=label,
            annotation_position="bottom right",
            annotation_font_color="#6b7280",
        )

    fig.update_layout(
        title="Retention Curve Ã¢â‚¬â€ Will They Come Back?",
        xaxis_title="Days Inactive",
        yaxis_title="Probability of Return",
        yaxis_tickformat=".0%",
        height=450,
        showlegend=False,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_churn_by_segment(churn_segment: pd.DataFrame) -> go.Figure:
    """Bar chart: churn rate per segment."""
    # Sort by churn rate
    cs = churn_segment.sort_values("ChurnRate", ascending=False)

    fig = go.Figure()
    colors = []
    for _, row in cs.iterrows():
        idx = list(churn_segment.index).index(row.name)
        colors.append(SEGMENT_COLORS[idx % len(SEGMENT_COLORS)])

    fig.add_trace(
        go.Bar(
            x=cs["Segment"],
            y=cs["ChurnRate"],
            marker_color=colors,
            text=cs["ChurnRate"].apply(lambda x: f"{x:.1%}"),
            textposition="auto",
        )
    )

    fig.update_layout(
        title="Churn Rate by Customer Segment",
        xaxis_title="Segment",
        yaxis_title="Churn Rate",
        yaxis_tickformat=".0%",
        height=400,
        showlegend=False,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_roc_curves(model_results: list[dict[str, Any]]) -> go.Figure:
    """ROC curves for multiple models."""
    fig = go.Figure()

    for result in model_results:
        color = MODEL_COLORS.get(result["name"], "#6b7280")
        fig.add_trace(
            go.Scatter(
                x=result["fpr"],
                y=result["tpr"],
                mode="lines",
                name=f"{result['name']} (AUC={result['auc']:.3f})",
                line=dict(color=color, width=2),
            )
        )

    # Random baseline
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#d1d5db", dash="dash"),
            name="Random (AUC=0.500)",
        )
    )

    fig.update_layout(
        title="ROC Curves Ã¢â‚¬â€ Model Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_feature_importance(
    feature_importance: pd.Series, model_name: str
) -> go.Figure:
    """Horizontal bar chart of feature importance."""
    fi = feature_importance.sort_values(ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=fi.values,
            y=fi.index,
            orientation="h",
            marker_color="#2563eb",
        )
    )

    fig.update_layout(
        title=f"Feature Importance Ã¢â‚¬â€ {model_name}",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=max(300, len(fi) * 40),
        showlegend=False,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_confusion_matrix(cm: np.ndarray, model_name: str) -> go.Figure:
    """Confusion matrix heatmap."""
    labels = ["Active", "Churned"]

    # Annotations
    text = [[f"{cm[i][j]:,}" for j in range(2)] for i in range(2)]

    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale="Blues",
            showscale=False,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=18),
        )
    )

    fig.update_layout(
        title=f"Confusion Matrix Ã¢â‚¬â€ {model_name}",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=400,
        width=450,
        **LAYOUT_DEFAULTS,
    )
    return fig


def chart_precision_recall(model_results: list[dict[str, Any]]) -> go.Figure:
    """Precision-recall curves for multiple models."""
    fig = go.Figure()

    for result in model_results:
        color = MODEL_COLORS.get(result["name"], "#6b7280")
        fig.add_trace(
            go.Scatter(
                x=result["recall_curve"],
                y=result["precision_curve"],
                mode="lines",
                name=result["name"],
                line=dict(color=color, width=2),
            )
        )

    fig.update_layout(
        title="Precision-Recall Curves",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=450,
        **LAYOUT_DEFAULTS,
    )
    return fig
