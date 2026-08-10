"""RFM arithmetic, churn labelling, and the feature-window boundary."""

import pandas as pd

from customer_segmentation.features import (
    compute_churn_features,
    compute_rfm,
    compute_rfm_scaled,
    define_churn_labels,
)


def test_compute_rfm_arithmetic(tiny_transactions: pd.DataFrame) -> None:
    """R/F/M/T are computed against a reference date one day after the last order."""
    rfm = compute_rfm(tiny_transactions)

    # Reference date is 2024-01-12.
    assert rfm.loc["A", "Recency"] == 1  # last order 2024-01-11
    assert rfm.loc["A", "Frequency"] == 2  # two distinct invoices
    assert rfm.loc["A", "Monetary"] == 30.0  # 10 + 20
    assert rfm.loc["A", "Tenure"] == 11  # first order 2024-01-01

    assert rfm.loc["B", "Recency"] == 7
    assert rfm.loc["B", "Frequency"] == 1
    assert rfm.loc["B", "Monetary"] == 5.0


def test_compute_rfm_honours_explicit_reference_date(
    tiny_transactions: pd.DataFrame,
) -> None:
    """Passing a reference date shifts recency by exactly the offset."""
    rfm = compute_rfm(tiny_transactions, reference_date=pd.Timestamp("2024-02-01"))
    assert rfm.loc["A", "Recency"] == 21  # 2024-02-01 minus 2024-01-11


def test_compute_rfm_scaled_standardises(tiny_transactions: pd.DataFrame) -> None:
    """Scaled output is centred; Recency is left untransformed before scaling."""
    rfm = compute_rfm(tiny_transactions)
    rfm_log, rfm_scaled = compute_rfm_scaled(rfm)

    assert rfm_log.loc["A", "Monetary"] < rfm.loc["A", "Monetary"]  # log1p applied
    assert rfm_log.loc["A", "Recency"] == rfm.loc["A", "Recency"]  # not transformed
    for col in rfm_scaled.columns:
        assert abs(rfm_scaled[col].mean()) < 1e-9


def test_define_churn_labels_splits_on_cutoff(
    tiny_transactions: pd.DataFrame,
) -> None:
    """A customer active after the cutoff is not churned; one who is not, is."""
    cutoff = pd.Timestamp("2024-01-10")
    ids = pd.Index(["A", "B"], name="Customer ID")

    churn = define_churn_labels(tiny_transactions, cutoff, ids)

    assert churn.loc["A"] == 0  # ordered again on 2024-01-11
    assert churn.loc["B"] == 1  # last seen 2024-01-05


def test_churn_features_ignore_post_cutoff_transactions(
    straddling_cutoff: pd.DataFrame,
) -> None:
    """The feature window stops at the cutoff.

    This is the leakage guard. Churn is defined by behaviour after the cutoff, so
    any feature that can see across it makes the model look better than it is. The
    post-cutoff order here is 1000.0 on a new StockCode; if either shows up in the
    features, the boundary has been crossed.
    """
    cutoff = pd.Timestamp("2024-01-10")
    pre = straddling_cutoff[straddling_cutoff["InvoiceDate"] < cutoff]
    rfm = compute_rfm(pre, reference_date=cutoff)
    segments = pd.Series([0], index=pd.Index(["A"], name="Customer ID"))

    features = compute_churn_features(straddling_cutoff, cutoff, rfm, segments)

    assert features.loc["A", "UniqueProducts"] == 2  # X and Y, never Z
    assert features.loc["A", "AvgOrderValue"] == 10.0  # the 1000.0 order is invisible
    assert features.loc["A", "Tenure"] == 4  # 2024-01-01 to 2024-01-05
    assert features.loc["A", "AvgDaysBetween"] == 4.0


def test_single_order_customers_get_filled_features(
    tiny_transactions: pd.DataFrame,
) -> None:
    """A customer with one order has no gap to average; it fills to 0, not NaN."""
    cutoff = pd.Timestamp("2024-01-12")
    rfm = compute_rfm(tiny_transactions, reference_date=cutoff)
    segments = pd.Series([0, 1], index=pd.Index(["A", "B"], name="Customer ID"))

    features = compute_churn_features(tiny_transactions, cutoff, rfm, segments)

    assert features.loc["B", "AvgDaysBetween"] == 0.0
    assert features["AvgOrderValue"].notna().all()
