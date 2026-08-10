"""Segment profiling — naming, statistics, and business interpretation."""

import numpy as np
import pandas as pd

# Standard segment names, ordered by business value
SEGMENT_NAMES = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "Win-Back Targets",
    "Lost",
    "Segment 6",
]


def profile_segments(
    rfm: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Compute per-segment statistics and assign business names.

    Segments are named by sorting on a composite score that considers
    Monetary (high = good), Recency (low = good), and Tenure (context).

    Returns:
        DataFrame with one row per segment: name, size, mean R/F/M/T, revenue share.
    """
    rfm_labeled = rfm.copy()
    rfm_labeled["Cluster"] = labels

    has_tenure = "Tenure" in rfm.columns

    # Compute segment stats
    agg_dict = {
        "Size": ("Recency", "size"),
        "Recency_Mean": ("Recency", "mean"),
        "Frequency_Mean": ("Frequency", "mean"),
        "Monetary_Mean": ("Monetary", "mean"),
        "Monetary_Total": ("Monetary", "sum"),
        "Recency_Median": ("Recency", "median"),
        "Frequency_Median": ("Frequency", "median"),
        "Monetary_Median": ("Monetary", "median"),
    }
    if has_tenure:
        agg_dict["Tenure_Mean"] = ("Tenure", "mean")
        agg_dict["Tenure_Median"] = ("Tenure", "median")

    stats = rfm_labeled.groupby("Cluster").agg(**agg_dict)

    total_revenue = stats["Monetary_Total"].sum()
    stats["Revenue_Share"] = stats["Monetary_Total"] / total_revenue

    # Sort by value: high monetary, low recency = best segment
    stats["SortKey"] = stats["Monetary_Mean"] / (stats["Recency_Mean"] + 1)
    stats = stats.sort_values("SortKey", ascending=False)

    # Assign names based on rank
    n_clusters = len(stats)
    names = (
        SEGMENT_NAMES[:n_clusters]
        if n_clusters <= len(SEGMENT_NAMES)
        else [f"Segment {i}" for i in range(n_clusters)]
    )
    stats["Name"] = names

    stats = stats.drop(columns=["SortKey"])

    print("\nSegment Profiles:")
    for _, row in stats.iterrows():
        tenure_str = f" | T={row['Tenure_Mean']:>5.0f}d" if has_tenure else ""
        print(
            f"  {row['Name']:20s} | {row['Size']:>5,} customers | "
            f"R={row['Recency_Mean']:>5.0f}d | F={row['Frequency_Mean']:>4.1f} | "
            f"M=${row['Monetary_Mean']:>8,.0f}{tenure_str} | "
            f"Rev={row['Revenue_Share']:.1%}"
        )

    return stats


def get_cluster_name_mapping(profile: pd.DataFrame) -> dict[int, str]:
    """Return dict mapping cluster label → business name."""
    return dict(zip(profile.index, profile["Name"], strict=True))


def compute_churn_by_segment(
    churn_labels: pd.Series,
    cluster_labels: pd.Series,
    name_mapping: dict[int, str],
) -> pd.DataFrame:
    """Compute churn rate per segment.

    Returns:
        DataFrame with segment name, customer count, churn count, churn rate.
    """
    combined = pd.DataFrame(
        {
            "Cluster": cluster_labels,
            "Churned": churn_labels,
        }
    )

    result = combined.groupby("Cluster").agg(
        Customers=("Churned", "size"),
        Churned=("Churned", "sum"),
    )
    result["ChurnRate"] = result["Churned"] / result["Customers"]
    result["Segment"] = result.index.map(name_mapping)

    print("\nChurn by Segment:")
    for _, row in result.iterrows():
        print(
            f"  {row['Segment']:20s} | {row['ChurnRate']:.1%} churn rate "
            f"({row['Churned']:,} / {row['Customers']:,})"
        )

    return result
