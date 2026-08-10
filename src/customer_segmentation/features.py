"""RFM and extended feature engineering."""

from datetime import timedelta

import numpy as np
import pandas as pd


def compute_rfm(
    df: pd.DataFrame, reference_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary for each customer.

    Args:
        df: Cleaned transactions with Customer ID, InvoiceDate, Invoice, Amount.
        reference_date: Date to measure recency from. Defaults to the day after
            the last transaction.

    Returns:
        DataFrame indexed by Customer ID with R, F, M columns.
    """
    if reference_date is None:
        reference_date = df["InvoiceDate"].max() + timedelta(days=1)

    rfm = df.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Amount", "sum"),
        Tenure=("InvoiceDate", lambda x: (reference_date - x.min()).days),
    )

    print(f"RFMT computed for {len(rfm):,} customers")
    for column, unit in [
        ("Recency", "days"),
        ("Frequency", "orders"),
        ("Monetary", ""),
        ("Tenure", "days"),
    ]:
        median = rfm[column].median()
        low, high = rfm[column].min(), rfm[column].max()
        print(f"  {column + ':':<11}median={median:.0f} {unit}, range=[{low}, {high}]")

    return rfm


def compute_rfm_scaled(rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Log-transform skewed features and standardize.

    Returns:
        Tuple of (log-transformed RFMT, standardized RFMT).
    """
    from sklearn.preprocessing import StandardScaler

    rfm_log = rfm.copy()
    rfm_log["Frequency"] = np.log1p(rfm_log["Frequency"])
    rfm_log["Monetary"] = np.log1p(rfm_log["Monetary"])
    if "Tenure" in rfm_log.columns:
        rfm_log["Tenure"] = np.log1p(rfm_log["Tenure"])

    scaler = StandardScaler()
    rfm_scaled = pd.DataFrame(
        scaler.fit_transform(rfm_log),
        index=rfm_log.index,
        columns=rfm_log.columns,
    )

    return rfm_log, rfm_scaled


def compute_churn_features(
    df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    rfm: pd.DataFrame,
    cluster_labels: pd.Series,
) -> pd.DataFrame:
    """Build extended features for churn prediction using data before cutoff.

    Args:
        df: Full cleaned transaction data.
        cutoff_date: Only use transactions before this date for features.
        rfm: Pre-computed RFM (should be based on pre-cutoff data).
        cluster_labels: Segment assignments from clustering.

    Returns:
        DataFrame with churn prediction features per customer.
    """
    pre = df[df["InvoiceDate"] < cutoff_date].copy()

    # Base: RFM features
    features = rfm.copy()

    # Add segment membership as a feature
    features["Segment"] = cluster_labels

    # Average order value
    order_totals = pre.groupby(["Customer ID", "Invoice"])["Amount"].sum()
    avg_order = order_totals.groupby("Customer ID").mean()
    features["AvgOrderValue"] = avg_order

    # Days between orders (purchase regularity)
    order_dates = (
        pre.groupby(["Customer ID", "Invoice"])["InvoiceDate"].min().reset_index()
    )
    order_dates = order_dates.sort_values(["Customer ID", "InvoiceDate"])
    order_dates["DaysBetween"] = (
        order_dates.groupby("Customer ID")["InvoiceDate"].diff().dt.days
    )

    avg_days_between = order_dates.groupby("Customer ID")["DaysBetween"].mean()
    features["AvgDaysBetween"] = avg_days_between

    # Unique products purchased (variety)
    features["UniqueProducts"] = pre.groupby("Customer ID")["StockCode"].nunique()

    # Tenure: days between first and last purchase
    tenure = pre.groupby("Customer ID")["InvoiceDate"].agg(["min", "max"])
    features["Tenure"] = (tenure["max"] - tenure["min"]).dt.days

    # Fill NaN for customers with single orders
    features["AvgDaysBetween"] = features["AvgDaysBetween"].fillna(0)
    features["AvgOrderValue"] = features["AvgOrderValue"].fillna(features["Monetary"])

    return features


def define_churn_labels(
    df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    all_customer_ids: pd.Index,
) -> pd.Series:
    """Define churn: customers who made no purchase after the cutoff date.

    Args:
        df: Full cleaned transaction data.
        cutoff_date: Date that separates feature window from outcome window.
        all_customer_ids: All customer IDs present in the feature window.

    Returns:
        Series of 0/1 indexed by Customer ID. 1 = churned (no post-cutoff purchase).
    """
    post = df[df["InvoiceDate"] >= cutoff_date]
    active_after = set(post["Customer ID"].unique())

    churn = pd.Series(
        [0 if cid in active_after else 1 for cid in all_customer_ids],
        index=all_customer_ids,
        name="Churned",
    )

    churn_rate = churn.mean()
    print(f"Churn definition: no purchase after {cutoff_date.date()}")
    print(f"  Churned: {churn.sum():,} ({churn_rate:.1%})")
    print(f"  Active:  {(~churn.astype(bool)).sum():,} ({1 - churn_rate:.1%})")

    return churn
