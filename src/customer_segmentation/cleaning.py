"""Data cleaning for the Online Retail II dataset."""

import pandas as pd


def load_and_clean(filepath: str | object) -> pd.DataFrame:
    """Load the Online Retail II Excel file and perform cleaning.

    Returns a cleaned DataFrame with valid transactions only.
    """
    # Load both sheets (Year 2009-2010 and Year 2010-2011)
    df1 = pd.read_excel(filepath, sheet_name="Year 2009-2010")
    df2 = pd.read_excel(filepath, sheet_name="Year 2010-2011")
    df = pd.concat([df1, df2], ignore_index=True)

    initial_rows = len(df)

    # Drop rows without CustomerID (can't segment anonymous customers)
    df = df.dropna(subset=["Customer ID"])
    after_null_drop = len(df)

    # Convert Customer ID to string
    df["Customer ID"] = df["Customer ID"].astype(int).astype(str)

    # Remove cancelled orders (Invoice starts with 'C')
    df["Invoice"] = df["Invoice"].astype(str)
    df = df[~df["Invoice"].str.startswith("C")]
    after_cancel_drop = len(df)

    # Remove zero or negative quantities
    df = df[df["Quantity"] > 0]

    # Remove zero or negative prices
    df = df[df["Price"] > 0]
    after_price_drop = len(df)

    # Add total amount column
    df["Amount"] = df["Quantity"] * df["Price"]

    # Ensure InvoiceDate is datetime
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    print("Data cleaning summary:")
    print(f"  Initial rows:           {initial_rows:>10,}")
    steps = [
        ("After dropping null ID", after_null_drop, initial_rows),
        ("After removing cancels", after_cancel_drop, after_null_drop),
        ("After price/qty filter", after_price_drop, after_cancel_drop),
    ]
    for label, remaining, previous in steps:
        print(f"  {label + ':':<24}{remaining:>10,} (removed {previous - remaining:,})")
    print(f"  Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
    print(f"  Unique customers: {df['Customer ID'].nunique():,}")

    return df
