"""
Transaction log loading. This is what realized_pnl() needed before it
could be implemented (FIFO lot matching requires actual trade history,
not just current holdings) -- both are now built. This module only loads
and validates; the FIFO matching engine that actually computes realized
P&L lives in src/analytics/performance.py, alongside the other return/P&L
math.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_PATH = "data/transactions.csv"
REQUIRED_COLUMNS = {"date", "ticker", "side", "shares", "price"}
VALID_SIDES = {"BUY", "SELL"}


def load_transactions(path: str = DEFAULT_PATH) -> pd.DataFrame:
    """
    Load the transaction log from CSV. Validates schema and side values
    up front (fail on load, with a clear message, rather than a confusing
    error deep inside FIFO matching) and parses `date` to an actual
    datetime so chronological sorting is a real sort, not a string sort
    that happens to work for YYYY-MM-DD.
    """
    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"transactions file is missing columns: {missing}")

    invalid_sides = set(df["side"].unique()) - VALID_SIDES
    if invalid_sides:
        raise ValueError(f"transactions file has invalid side values: {invalid_sides} (expected BUY/SELL)")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df
