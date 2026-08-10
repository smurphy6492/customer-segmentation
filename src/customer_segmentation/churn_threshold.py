"""Data-driven churn threshold analysis.

Two approaches:
1. Inter-purchase interval distribution — percentiles of gaps between orders
2. Retention curve — P(customer returns | inactive for N days)
"""

import pandas as pd


def compute_interpurchase_intervals(df: pd.DataFrame) -> pd.Series:
    """Compute days between consecutive orders per customer.

    Only includes customers with 2+ orders.

    Returns:
        Series of inter-purchase intervals in days.
    """
    # Get one row per order (earliest timestamp per invoice per customer)
    orders = (
        df.groupby(["Customer ID", "Invoice"])["InvoiceDate"]
        .min()
        .reset_index()
        .sort_values(["Customer ID", "InvoiceDate"])
    )

    # Compute gap between consecutive orders per customer
    orders["DaysSincePrev"] = (
        orders.groupby("Customer ID")["InvoiceDate"].diff().dt.days
    )

    intervals = orders["DaysSincePrev"].dropna()

    print(
        f"Inter-purchase intervals: {len(intervals):,} gaps "
        f"from {orders['Customer ID'].nunique():,} customers"
    )
    for p in [50, 75, 90, 95, 99]:
        print(f"  P{p}: {intervals.quantile(p / 100):.0f} days")

    return intervals


def compute_retention_curve(
    df: pd.DataFrame,
    max_days: int = 365,
    day_step: int = 5,
) -> pd.DataFrame:
    """For each inactivity threshold N, compute what fraction of customers returned.

    Method: for every gap where a customer was inactive for >= N days,
    did they eventually make another purchase? This gives us
    P(return | inactive for N days).

    Args:
        df: Cleaned transaction data.
        max_days: Maximum inactivity to evaluate.
        day_step: Step size for the threshold grid.

    Returns:
        DataFrame with columns: days_inactive, return_rate, n_observations.
    """
    # Get order-level data per customer
    orders = (
        df.groupby(["Customer ID", "Invoice"])["InvoiceDate"]
        .min()
        .reset_index()
        .sort_values(["Customer ID", "InvoiceDate"])
    )

    # For each customer, compute all gaps and whether they returned after each gap
    orders["NextOrderDate"] = orders.groupby("Customer ID")["InvoiceDate"].shift(-1)
    orders["GapDays"] = (orders["NextOrderDate"] - orders["InvoiceDate"]).dt.days

    # Also need to know: for the LAST order of each customer, did they ever return?
    # If NextOrderDate is NaT, they didn't return (right-censored).
    # We need the gap from their last order to the end of the dataset.
    dataset_end = df["InvoiceDate"].max()
    last_orders = orders.groupby("Customer ID").tail(1).copy()
    last_orders["GapDays"] = (dataset_end - last_orders["InvoiceDate"]).dt.days
    last_orders["Returned"] = False

    # For non-last orders, customer did return (we see the next order)
    non_last = orders[orders["NextOrderDate"].notna()].copy()
    non_last["Returned"] = True

    # Combine: each row is an "inactivity observation"
    # For non-last: we know the gap length AND that they returned
    # For last: gap runs to the dataset end, and they did not return in our window
    all_gaps = pd.concat(
        [
            non_last[["Customer ID", "InvoiceDate", "GapDays", "Returned"]],
            last_orders[["Customer ID", "InvoiceDate", "GapDays", "Returned"]],
        ],
        ignore_index=True,
    )

    # For each threshold N: of all observations where gap >= N, what fraction returned?
    thresholds = list(range(day_step, max_days + 1, day_step))
    results = []

    for n in thresholds:
        subset = all_gaps[all_gaps["GapDays"] >= n]
        if len(subset) == 0:
            break
        return_rate = subset["Returned"].mean()
        results.append(
            {
                "days_inactive": n,
                "return_rate": return_rate,
                "n_observations": len(subset),
            }
        )

    curve = pd.DataFrame(results)

    # Find the inflection point — where return rate drops below key thresholds
    for threshold in [0.50, 0.25, 0.10, 0.05]:
        below = curve[curve["return_rate"] <= threshold]
        if not below.empty:
            days = below.iloc[0]["days_inactive"]
            rate = below.iloc[0]["return_rate"]
            print(
                f"  Return rate drops below {threshold:.0%} "
                f"at {days:.0f} days (actual: {rate:.1%})"
            )

    return curve


def recommend_churn_threshold(
    intervals: pd.Series,
    retention_curve: pd.DataFrame,
) -> int:
    """Recommend a churn threshold based on both analyses.

    Uses the retention curve inflection point (return rate < 10%) as primary,
    cross-referenced with the inter-purchase interval P90.

    Returns:
        Recommended threshold in days.
    """
    # P90 of inter-purchase intervals
    p90 = int(intervals.quantile(0.90))

    # Retention curve: where does return rate drop below 10%?
    below_10 = retention_curve[retention_curve["return_rate"] <= 0.10]
    retention_threshold = (
        int(below_10.iloc[0]["days_inactive"]) if not below_10.empty else 180
    )

    # Also check where it drops below 25% (a more conservative threshold)
    below_25 = retention_curve[retention_curve["return_rate"] <= 0.25]
    retention_25 = int(below_25.iloc[0]["days_inactive"]) if not below_25.empty else 120

    print("\nChurn threshold recommendation:")
    print(
        f"  Inter-purchase P90: {p90} days "
        f"(90% of repeat purchases happen within this window)"
    )
    print(f"  Retention curve <25% return: {retention_25} days")
    print(f"  Retention curve <10% return: {retention_threshold} days")

    # Use the retention <10% threshold, rounded to nearest 15 days
    recommended = round(retention_threshold / 15) * 15
    print(f"  Recommended threshold: {recommended} days")

    return recommended
