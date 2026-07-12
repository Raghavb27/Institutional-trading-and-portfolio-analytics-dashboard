"""
Portfolio holdings and position-level analytics.

No brokerage is connected (that's a legitimate future extension via Alpaca
paper trading -- see README). For now, holdings are loaded from a CSV so the
rest of the dashboard has a realistic book to render against. Every function
here is pure (no I/O, no Streamlit caching) so it can be unit-tested with a
synthetic DataFrame with no network involved -- see tests/test_logic.py.
"""

from __future__ import annotations

import pandas as pd

from src import config


def load_sample_portfolio(path: str = config.SAMPLE_PORTFOLIO_PATH) -> pd.DataFrame:
    """Load holdings (ticker, shares, avg_cost, asset_class) from CSV."""
    df = pd.read_csv(path)
    required = {"ticker", "shares", "avg_cost", "asset_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"sample portfolio is missing columns: {missing}")
    return df


def compute_positions(holdings: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """
    Merge holdings with live quotes and compute position-level P&L.

    CASH has no market to quote: its "last_price" is defined as its own
    avg_cost (par value), so market_value == cost_basis == the cash amount
    and unrealized P&L is correctly zero rather than NaN.
    """
    positions = holdings.merge(quotes, on="ticker", how="left")

    is_cash = positions["ticker"].isin(config.NO_QUOTE_TICKERS)
    positions.loc[is_cash, "last_price"] = positions.loc[is_cash, "avg_cost"]

    missing_price = positions["last_price"].isna()
    if missing_price.any():
        # Quote fetch failed for this ticker (e.g. rate-limited) -- fall back
        # to cost basis so the row still renders instead of breaking the page,
        # but it will show zero unrealized P&L rather than a stale gain/loss.
        positions.loc[missing_price, "last_price"] = positions.loc[missing_price, "avg_cost"]

    positions["market_value"] = positions["shares"] * positions["last_price"]
    positions["cost_basis"] = positions["shares"] * positions["avg_cost"]
    positions["unrealized_pnl"] = positions["market_value"] - positions["cost_basis"]
    positions["unrealized_pnl_pct"] = (
        positions["unrealized_pnl"] / positions["cost_basis"].replace(0, pd.NA) * 100
    ).fillna(0.0)

    return positions


def attach_sectors(positions: pd.DataFrame, sector_lookup) -> pd.DataFrame:
    """
    Attach a `sector` column using the supplied lookup function
    (typically src.data.market_data.get_sector, injected so this stays
    testable without a live data dependency).
    """
    positions = positions.copy()
    positions["sector"] = positions["ticker"].map(sector_lookup)
    return positions


def compute_allocation(positions: pd.DataFrame, by: str) -> pd.DataFrame:
    """
    Portfolio weight by an arbitrary column (`sector` or `asset_class`).
    Returns columns: <by>, market_value, weight_pct -- sorted descending
    by weight so the largest slice is always first (matters for both the
    table and the donut chart legend order).
    """
    total = positions["market_value"].sum()
    grouped = (
        positions.groupby(by, as_index=False)["market_value"]
        .sum()
        .sort_values("market_value", ascending=False)
    )
    grouped["weight_pct"] = grouped["market_value"] / total * 100 if total else 0.0
    return grouped.reset_index(drop=True)


def portfolio_summary(positions: pd.DataFrame) -> dict:
    """Top-line numbers for the summary strip at the top of the Portfolio tab."""
    market_value = positions["market_value"].sum()
    cost_basis = positions["cost_basis"].sum()
    unrealized_pnl = market_value - cost_basis
    unrealized_pnl_pct = (unrealized_pnl / cost_basis * 100) if cost_basis else 0.0
    return {
        "market_value": market_value,
        "cost_basis": cost_basis,
        "unrealized_pnl": unrealized_pnl,
        "unrealized_pnl_pct": unrealized_pnl_pct,
        "position_count": len(positions),
    }


def portfolio_nav_history(holdings: pd.DataFrame, price_histories: dict) -> pd.Series:
    """
    Reconstructs a hypothetical portfolio NAV time series: today's share
    counts multiplied by each ticker's historical Close price, summed per
    date. This is NOT actual realized performance since inception -- it
    assumes the current book was held constant over the whole lookback
    window. That distinction is exactly why this and
    analytics.performance.realized_pnl() are different, deliberately:
    realized_pnl() uses actual trade-level history (data/transactions.csv)
    and doesn't share this reconstruction caveat -- this function does,
    since it's built from current holdings projected backward, not from
    a trade log.

    price_histories: {ticker: pd.Series of Close prices, date-indexed},
    built by calling market_data.get_close_series() per ticker. CASH isn't
    a fetchable ticker -- it contributes a flat shares * avg_cost on every
    date instead.

    Dates are aligned via inner join (a date must exist in every equity
    ticker's history to count) -- for this sample portfolio's US-listed
    names that's not a practical restriction, but it's worth knowing: a
    ticker with a materially different trading calendar would shrink the
    usable date range for everyone, not just itself.

    Tickers with no usable history at all (empty/missing from
    price_histories) are silently excluded rather than raising -- a
    documented trade-off for a demo data layer, not production-grade
    stale-price handling.

    Returns an empty Series if no equity ticker has usable history.
    """
    equity_holdings = holdings[~holdings["ticker"].isin(config.NO_QUOTE_TICKERS)]
    position_series = []
    for _, row in equity_holdings.iterrows():
        prices = price_histories.get(row["ticker"])
        if prices is None or prices.empty:
            continue
        position_series.append(prices * row["shares"])

    if not position_series:
        return pd.Series(dtype=float)

    nav = pd.concat(position_series, axis=1).dropna(how="any").sum(axis=1)

    cash_holdings = holdings[holdings["ticker"].isin(config.NO_QUOTE_TICKERS)]
    cash_value = (cash_holdings["shares"] * cash_holdings["avg_cost"]).sum()

    return (nav + cash_value).sort_index()
