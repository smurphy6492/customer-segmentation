"""Inter-purchase intervals and the threshold recommendation."""

import pandas as pd

from customer_segmentation.churn_threshold import (
    compute_interpurchase_intervals,
    compute_retention_curve,
    recommend_churn_threshold,
)


def test_interpurchase_intervals_measure_gaps_between_orders() -> None:
    """One gap per order after a customer's first; single-order customers add none."""
    df = pd.DataFrame(
        {
            "Customer ID": ["A", "A", "A", "B"],
            "Invoice": ["1", "2", "3", "4"],
            "InvoiceDate": pd.to_datetime(
                ["2024-01-01", "2024-01-11", "2024-01-31", "2024-01-05"]
            ),
            "Amount": [1.0, 1.0, 1.0, 1.0],
        }
    )

    intervals = compute_interpurchase_intervals(df)

    assert sorted(intervals.tolist()) == [10.0, 20.0]  # B contributes nothing


def test_retention_curve_is_monotone_in_observations() -> None:
    """Raising the inactivity threshold can only shrink the observation pool."""
    df = pd.DataFrame(
        {
            "Customer ID": ["A"] * 4 + ["B"] * 3,
            "Invoice": [str(i) for i in range(7)],
            "InvoiceDate": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-20",
                    "2024-03-01",
                    "2024-06-01",
                    "2024-01-02",
                    "2024-02-15",
                    "2024-05-01",
                ]
            ),
            "Amount": [1.0] * 7,
        }
    )

    curve = compute_retention_curve(df, max_days=120, day_step=10)

    assert list(curve["n_observations"]) == sorted(
        curve["n_observations"], reverse=True
    )
    assert curve["return_rate"].between(0.0, 1.0).all()


def test_recommend_threshold_rounds_to_nearest_fifteen_days() -> None:
    """The published 180-day threshold comes from this rounding step.

    The retention curve first drops to 10% at 175 days; 175/15 rounds to 12, giving
    180. Pinning it here means a change to the rounding rule cannot silently move
    the headline number.
    """
    intervals = pd.Series([30.0, 60.0, 90.0, 120.0, 134.0])
    curve = pd.DataFrame(
        {
            "days_inactive": [50, 100, 150, 175, 200],
            "return_rate": [0.60, 0.40, 0.20, 0.09, 0.04],
            "n_observations": [500, 300, 150, 80, 40],
        }
    )

    assert recommend_churn_threshold(intervals, curve) == 180


def test_recommend_threshold_falls_back_when_curve_never_drops() -> None:
    """A curve that never reaches 10% return still yields a usable default."""
    intervals = pd.Series([10.0, 20.0, 30.0])
    curve = pd.DataFrame(
        {
            "days_inactive": [50, 100],
            "return_rate": [0.80, 0.60],
            "n_observations": [100, 50],
        }
    )

    assert recommend_churn_threshold(intervals, curve) == 180
