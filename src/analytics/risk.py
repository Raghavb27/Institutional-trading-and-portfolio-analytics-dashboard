"""
Risk analytics -- Phase 3.

Everything here consumes daily return series (from performance.daily_return)
or price series, not raw quotes -- this module has no yfinance dependency
of its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics import performance

TRADING_DAYS_PER_YEAR = 252


def rolling_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    """
    Annualized rolling volatility: returns.rolling(window).std() * sqrt(252)

    The first `window - 1` points are NaN (not enough history yet to fill
    the window) -- left in place rather than dropped, since this gets
    charted against a date axis and Plotly handles a NaN-prefixed line
    fine (it just starts drawing once data exists).
    """
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def rolling_returns(prices: pd.Series, window: int) -> pd.Series:
    """
    Trailing N-day return at each point: (P_t / P_{t-window}) - 1
    Distinct from cumulative_return (return since inception) -- this is
    "how did the last `window` days go," recomputed at every point.
    """
    return prices / prices.shift(window) - 1


def portfolio_beta(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    """
    Beta = Cov(asset_returns, market_returns) / Var(market_returns)

    Aligns on the common date index first so a mismatched trading calendar
    doesn't silently corrupt the covariance. Returns NaN (not 0.0) when
    beta can't be computed -- near-zero market variance, or no overlapping
    dates -- since 0.0 would misleadingly read as "measured zero
    correlation" rather than "undefined."

    Uses a variance floor (1e-12) rather than `== 0`: a genuinely constant
    series' floating-point variance is never exactly zero (summing squared
    deviations of identical floats still leaves ~1e-36-scale rounding
    noise, confirmed empirically, not just in theory), so an exact
    equality check silently never fires and lets a near-zero denominator
    through -- which produces a wildly unstable beta instead of a clean
    "undefined" signal. 1e-12 sits ~1e7 below real daily-return variance
    (~1e-4 to 1e-5 scale) and ~1e23 above the float-noise floor, so it
    can't misfire on real data in either direction.
    """
    aligned = pd.concat(
        [asset_returns.rename("asset"), market_returns.rename("market")], axis=1
    ).dropna(how="any")
    if len(aligned) < 2 or aligned["market"].var() < 1e-12:
        return float("nan")
    return float(aligned["asset"].cov(aligned["market"]) / aligned["market"].var())


def build_returns_frame(price_histories: dict) -> pd.DataFrame:
    """
    Wide DataFrame of daily returns, one column per ticker, from
    {ticker: price Series} -- the upstream work correlation_matrix()
    needs before it can just call .corr(). Inner-joined on date: same
    trade-off as portfolio_nav_history (a short-history ticker shrinks
    the usable range for every column, not just its own).

    Tickers with no usable price history are silently excluded (their
    column just doesn't appear) rather than raising.
    """
    returns = {}
    for ticker, prices in price_histories.items():
        if prices is None or prices.empty:
            continue
        returns[ticker] = performance.daily_return(prices)
    if not returns:
        return pd.DataFrame()
    return pd.DataFrame(returns).dropna(how="any")


def correlation_matrix(returns_by_ticker: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise correlation across holdings' daily return series.
    returns_by_ticker: wide DataFrame (one column per ticker), typically
    from build_returns_frame() -- this function itself is a one-liner,
    the real work already happened upstream.
    """
    if returns_by_ticker.empty:
        return pd.DataFrame()
    return returns_by_ticker.corr()


def max_drawdown(cumulative_returns: pd.Series) -> pd.Series:
    """
    Drawdown at each point relative to the running peak:
    dd_t = (1 + cumulative_returns_t) / (1 + cumulative_returns).cummax() - 1
    Always <= 0 by construction. Caller gets the single headline "max
    drawdown" number via `.min()` on the returned series.
    """
    wealth_index = 1 + cumulative_returns
    running_peak = wealth_index.cummax()
    return wealth_index / running_peak - 1


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical (non-parametric) VaR: the `1 - confidence` percentile of
    the historical return distribution, reported as a positive loss
    magnitude (95% VaR of 2.3% means "on the worst 5% of days in this
    sample, you lost at least 2.3%" -- not phrased as a negative return).

    Returns NaN for an empty series -- 0.0 would misleadingly read as
    "zero risk" rather than "no data to estimate risk from." This is
    historical VaR specifically: it assumes the future resembles the
    sample period, which is a real limitation worth being able to name,
    not a footnote to bury.
    """
    if returns.empty:
        return float("nan")
    return float(-returns.quantile(1 - confidence))
