"""Shared fixtures — small hand-built frames with known answers."""

import pandas as pd
import pytest


@pytest.fixture
def tiny_transactions() -> pd.DataFrame:
    """Three orders across two customers, with arithmetic that is checkable by hand.

    Customer A: orders on 2024-01-01 (10.0) and 2024-01-11 (20.0)
    Customer B: one order on 2024-01-05 (5.0)

    Last transaction is 2024-01-11, so the default reference date is 2024-01-12.
    """
    return pd.DataFrame(
        {
            "Customer ID": ["A", "A", "B"],
            "Invoice": ["1", "2", "3"],
            "StockCode": ["X", "Y", "X"],
            "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-01-11", "2024-01-05"]),
            "Amount": [10.0, 20.0, 5.0],
        }
    )


@pytest.fixture
def straddling_cutoff() -> pd.DataFrame:
    """One customer with two small pre-cutoff orders and one large post-cutoff order.

    The post-cutoff order is deliberately extreme (1000.0, a new StockCode) so that
    any feature contaminated by it fails loudly rather than subtly.
    """
    return pd.DataFrame(
        {
            "Customer ID": ["A", "A", "A"],
            "Invoice": ["1", "2", "999"],
            "StockCode": ["X", "Y", "Z"],
            "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-01-05", "2024-02-01"]),
            "Amount": [10.0, 10.0, 1000.0],
        }
    )


@pytest.fixture
def churn_feature_frame() -> tuple[pd.DataFrame, pd.Series]:
    """Forty customers with every column prepare_churn_data looks for.

    Churn alternates so a stratified split always has both classes.
    """
    n = 40
    idx = pd.Index([f"C{i:03d}" for i in range(n)], name="Customer ID")
    features = pd.DataFrame(
        {
            "Recency": [i * 3 for i in range(n)],
            "Frequency": [1 + (i % 7) for i in range(n)],
            "Monetary": [50.0 + i * 10 for i in range(n)],
            "Segment": [i % 5 for i in range(n)],
            "AvgOrderValue": [25.0 + i for i in range(n)],
            "AvgDaysBetween": [float(i % 30) for i in range(n)],
            "UniqueProducts": [2 + (i % 11) for i in range(n)],
            "Tenure": [100 + i * 2 for i in range(n)],
        },
        index=idx,
    )
    labels = pd.Series([i % 2 for i in range(n)], index=idx, name="Churned")
    return features, labels
