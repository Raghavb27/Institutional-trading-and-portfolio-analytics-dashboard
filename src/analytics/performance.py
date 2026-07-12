"""
Performance analytics -- Phase 2.

daily_return, cumulative_return, sharpe_ratio, benchmark_comparison, and
realized_pnl (FIFO lot matching against data/transactions.csv) are all
implemented and wired into the Performance tab.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def daily_return(prices: pd.Series) -> pd.Series:
    """
    Simple day-over-day return: r_t = (P_t / P_{t-1}) - 1

    Drops the leading NaN (no prior day for the first observation) so every
    downstream consumer (cumulative_return, sharpe_ratio, ...) gets a clean
    series without each needing its own NaN handling.
    """
    return prices.pct_change().dropna()


def cumulative_return(returns: pd.Series) -> pd.Series:
    """Compounded cumulative return series: (1 + r).cumprod() - 1"""
    return (1 + returns).cumprod() - 1


def _simulate_fifo(transactions: pd.DataFrame) -> dict:
    """
    Shared FIFO simulation engine, one pass per ticker in chronological
    order: each SELL matches against the oldest open BUY lot(s) first.
    compute_realized_pnl_by_ticker() and compute_open_positions() both
    derive their output from this single simulation rather than each
    re-implementing the matching loop.

    Returns {ticker: {"realized_pnl": float, "shares_sold": float,
    "open_lots": [[shares, price], ...]}}.

    Raises ValueError on a SELL that exceeds that ticker's open shares at
    that point in the log -- this is a long-only model (no short-selling),
    so an oversell means the input data is inconsistent, not something to
    silently clamp.
    """
    if transactions.empty:
        # Guards a truly columnless pd.DataFrame(), not just an empty-but-
        # correctly-columned one -- .sort_values("date") KeyErrors on the
        # former, and load_transactions() isn't the only legal caller.
        return {}

    state = {}
    for ticker, group in transactions.sort_values("date").groupby("ticker"):
        open_lots: deque = deque()
        realized = 0.0
        shares_sold = 0.0

        for _, txn in group.iterrows():
            side = txn["side"]
            if side == "BUY":
                open_lots.append([txn["shares"], txn["price"]])
            elif side == "SELL":
                remaining_to_sell = txn["shares"]
                while remaining_to_sell > 0:
                    if not open_lots:
                        raise ValueError(
                            f"{ticker}: SELL of {txn['shares']} on {txn['date'].date()} "
                            f"exceeds open shares -- no long position left to close "
                            f"(this is a long-only model, no short-selling)."
                        )
                    lot = open_lots[0]
                    matched = min(lot[0], remaining_to_sell)
                    realized += matched * (txn["price"] - lot[1])
                    lot[0] -= matched
                    remaining_to_sell -= matched
                    shares_sold += matched
                    if lot[0] == 0:
                        open_lots.popleft()
            else:
                raise ValueError(f"{ticker}: unknown side {side!r} (expected 'BUY' or 'SELL')")

        state[ticker] = {"realized_pnl": realized, "shares_sold": shares_sold, "open_lots": list(open_lots)}
    return state


def compute_realized_pnl_by_ticker(transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Per-ticker realized P&L via FIFO matching. Tickers with no SELL
    transactions at all are excluded from the output (nothing realized
    yet) rather than shown as a row of zeros.

    Returns columns: ticker, realized_pnl, shares_sold.
    """
    state = _simulate_fifo(transactions)
    rows = [
        {"ticker": ticker, "realized_pnl": s["realized_pnl"], "shares_sold": s["shares_sold"]}
        for ticker, s in state.items()
        if s["shares_sold"] > 0
    ]
    return pd.DataFrame(rows, columns=["ticker", "realized_pnl", "shares_sold"])


def realized_pnl(transactions: pd.DataFrame) -> float:
    """Total realized P&L across every ticker in the transaction log."""
    by_ticker = compute_realized_pnl_by_ticker(transactions)
    return float(by_ticker["realized_pnl"].sum()) if not by_ticker.empty else 0.0


def compute_open_positions(transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Remaining open shares and weighted-average cost per ticker, implied by
    the transaction log after all FIFO matching. Exists specifically to
    cross-validate against data/sample_portfolio.csv in tests: the two
    files are independent inputs that ought to describe the same book, and
    this is how that claim gets checked instead of just asserted.

    Returns columns: ticker, shares, avg_cost.
    """
    state = _simulate_fifo(transactions)
    rows = []
    for ticker, s in state.items():
        total_shares = sum(lot[0] for lot in s["open_lots"])
        if total_shares > 0:
            total_cost = sum(lot[0] * lot[1] for lot in s["open_lots"])
            rows.append({"ticker": ticker, "shares": total_shares, "avg_cost": total_cost / total_shares})
    return pd.DataFrame(rows, columns=["ticker", "shares", "avg_cost"])


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """
    Annualized Sharpe: (mean(excess) / std(r)) * sqrt(252)
    risk_free_rate is annual; converted internally to a daily rate.

    Returns 0.0 (rather than raising or returning inf/NaN) for an empty
    series or a zero-volatility series -- both are degenerate inputs where
    "Sharpe" isn't really defined, and 0.0 is a safer thing to render in
    the UI than a crash or an infinity symbol.
    """
    if returns.empty or returns.std() == 0:
        return 0.0
    daily_rf = (1 + risk_free_rate) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    excess = returns - daily_rf
    return float((excess.mean() / returns.std()) * np.sqrt(TRADING_DAYS_PER_YEAR))


def benchmark_comparison(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> pd.DataFrame:
    """
    Aligns portfolio vs. benchmark daily returns on their common date index
    (an inner join -- dates either series is missing are dropped, so a
    short-history ticker doesn't silently corrupt the comparison with
    phantom zeros), then builds cumulative return curves for overlay
    charting plus a per-date excess-return column that tracking_error()
    and annualized_alpha() consume.

    Returns an empty (but correctly columned) DataFrame if the two series
    share no common dates, rather than raising.
    """
    columns = ["portfolio_cum_return", "benchmark_cum_return", "excess_return"]
    aligned = pd.concat(
        [portfolio_returns.rename("portfolio"), benchmark_returns.rename("benchmark")], axis=1
    ).dropna(how="any")

    if aligned.empty:
        return pd.DataFrame(columns=columns)

    result = pd.DataFrame(index=aligned.index)
    result["portfolio_cum_return"] = cumulative_return(aligned["portfolio"])
    result["benchmark_cum_return"] = cumulative_return(aligned["benchmark"])
    result["excess_return"] = aligned["portfolio"] - aligned["benchmark"]
    return result[columns]


def tracking_error(comparison: pd.DataFrame) -> float:
    """
    Annualized tracking error: std(excess_return) * sqrt(252).
    Takes the DataFrame benchmark_comparison() returns, not raw returns --
    keeps this a one-line derived stat rather than re-deriving the alignment.
    """
    if comparison.empty:
        return 0.0
    return float(comparison["excess_return"].std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def annualized_alpha(comparison: pd.DataFrame) -> float:
    """
    Simple annualized alpha: mean(excess_return) * 252.
    "Simple" because this is excess return over the benchmark, not a
    regression-based (Jensen's) alpha adjusted for beta -- portfolio_beta()
    in risk.py (Phase 3) is the natural next step to build that properly.
    """
    if comparison.empty:
        return 0.0
    return float(comparison["excess_return"].mean() * TRADING_DAYS_PER_YEAR)
