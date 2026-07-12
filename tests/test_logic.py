"""
Unit tests for the portfolio and chart-building logic, run against synthetic
data. Deliberately does NOT touch src/data/market_data.py's yfinance calls --
those are thin, well-documented wrappers around a third-party API and are
better verified by actually running the app; what's worth unit-testing is
the computation this project owns: P&L, allocation weights, and cash
handling.

Run with: python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analytics import performance, risk
from src.data import market_data, portfolio, transactions as transactions_module, watchlists as watchlists_module
from src.visuals import charts


@pytest.fixture
def synthetic_quotes() -> pd.DataFrame:
    """Stands in for market_data.get_quotes() output."""
    return pd.DataFrame(
        [
            {"ticker": "AAPL", "last_price": 210.50, "previous_close": 208.00, "change": 2.50, "change_pct": 1.20, "volume": 45_000_000},
            {"ticker": "MSFT", "last_price": 298.00, "previous_close": 312.00, "change": -14.00, "change_pct": -4.49, "volume": 22_000_000},
            {"ticker": "JPM", "last_price": 150.00, "previous_close": 148.00, "change": 2.00, "change_pct": 1.35, "volume": 8_000_000},
            {"ticker": "XOM", "last_price": 90.00, "previous_close": 91.00, "change": -1.00, "change_pct": -1.10, "volume": 15_000_000},
            {"ticker": "JNJ", "last_price": 160.00, "previous_close": 159.00, "change": 1.00, "change_pct": 0.63, "volume": 6_000_000},
            {"ticker": "PG", "last_price": 145.00, "previous_close": 146.50, "change": -1.50, "change_pct": -1.02, "volume": 5_000_000},
            {"ticker": "AGG", "last_price": 97.50, "previous_close": 97.40, "change": 0.10, "change_pct": 0.10, "volume": 3_000_000},
            {"ticker": "GLD", "last_price": 210.00, "previous_close": 205.00, "change": 5.00, "change_pct": 2.44, "volume": 9_000_000},
        ]
    )


@pytest.fixture
def holdings() -> pd.DataFrame:
    return portfolio.load_sample_portfolio(str(Path(__file__).resolve().parent.parent / "data" / "sample_portfolio.csv"))


@pytest.fixture
def fake_sector_lookup():
    overrides = {"AGG": "Fixed Income", "GLD": "Commodities", "CASH": "Cash"}
    equity_sectors = {
        "AAPL": "Technology", "MSFT": "Technology", "JPM": "Financials",
        "XOM": "Energy", "JNJ": "Healthcare", "PG": "Consumer Staples",
    }
    return lambda ticker: overrides.get(ticker) or equity_sectors.get(ticker, "Unclassified")


@pytest.fixture
def positions(holdings, synthetic_quotes, fake_sector_lookup) -> pd.DataFrame:
    pos = portfolio.compute_positions(holdings, synthetic_quotes)
    return portfolio.attach_sectors(pos, fake_sector_lookup)


# ---------------------------------------------------------------------------
# Sample portfolio
# ---------------------------------------------------------------------------
def test_sample_portfolio_shape(holdings):
    assert len(holdings) == 9
    assert holdings["asset_class"].nunique() == 4


# ---------------------------------------------------------------------------
# compute_positions
# ---------------------------------------------------------------------------
def test_cash_uses_avg_cost_as_price_with_zero_pnl(holdings, synthetic_quotes):
    pos = portfolio.compute_positions(holdings, synthetic_quotes)
    cash_row = pos[pos["ticker"] == "CASH"].iloc[0]
    assert cash_row["last_price"] == cash_row["avg_cost"]
    assert cash_row["unrealized_pnl"] == 0


def test_position_pnl_matches_hand_calc(holdings, synthetic_quotes):
    pos = portfolio.compute_positions(holdings, synthetic_quotes)
    aapl = pos[pos["ticker"] == "AAPL"].iloc[0]
    expected_mv = 50 * 210.50
    expected_pnl = expected_mv - (50 * 165.20)
    assert aapl["market_value"] == pytest.approx(expected_mv)
    assert aapl["unrealized_pnl"] == pytest.approx(expected_pnl)


def test_missing_quote_falls_back_to_cost_basis_without_crashing(holdings, synthetic_quotes):
    """Simulates a partial fetch failure (e.g. one ticker rate-limited)."""
    partial = synthetic_quotes[synthetic_quotes["ticker"] != "AAPL"]
    pos = portfolio.compute_positions(holdings, partial)
    aapl = pos[pos["ticker"] == "AAPL"].iloc[0]
    assert aapl["unrealized_pnl"] == 0


def test_total_quote_failure_does_not_crash(holdings):
    """The real-world case this sandbox actually hits: every fetch fails,
    get_quotes() would return an empty-but-correctly-columned frame."""
    empty_quotes = pd.DataFrame(
        columns=["ticker", "last_price", "previous_close", "change", "change_pct", "volume"]
    )
    pos = portfolio.compute_positions(holdings, empty_quotes)
    assert len(pos) == len(holdings)
    assert (pos["unrealized_pnl"] == 0).all()


# ---------------------------------------------------------------------------
# attach_sectors / compute_allocation
# ---------------------------------------------------------------------------
def test_sector_overrides_apply(positions):
    assert positions.set_index("ticker").loc["GLD", "sector"] == "Commodities"
    assert positions["sector"].notna().all()


def test_sector_allocation_weights_sum_to_100(positions):
    alloc = portfolio.compute_allocation(positions, by="sector")
    assert alloc["weight_pct"].sum() == pytest.approx(100)
    assert (alloc["market_value"].diff().dropna() <= 0).all()  # sorted descending


def test_asset_class_allocation_covers_all_four_classes(positions):
    alloc = portfolio.compute_allocation(positions, by="asset_class")
    assert alloc["weight_pct"].sum() == pytest.approx(100)
    assert set(alloc["asset_class"]) == {"Equity", "Fixed Income", "Commodities", "Cash"}


# ---------------------------------------------------------------------------
# portfolio_summary
# ---------------------------------------------------------------------------
def test_summary_matches_position_totals(positions):
    summary = portfolio.portfolio_summary(positions)
    assert summary["market_value"] == pytest.approx(positions["market_value"].sum())
    assert summary["position_count"] == 9


# ---------------------------------------------------------------------------
# charts.py -- confirm figures build without exceptions
# ---------------------------------------------------------------------------
def test_allocation_donut_builds(positions):
    alloc = portfolio.compute_allocation(positions, by="sector")
    fig = charts.allocation_donut(alloc, "sector", "Allocation by Sector")
    assert len(fig.data) == 1


def test_pnl_bar_builds(positions):
    fig = charts.pnl_bar(positions)
    assert len(fig.data[0].x) == 9


def test_price_chart_builds():
    hist = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=30, freq="D"),
            "Open": [200 + i * 0.5 for i in range(30)],
            "High": [201 + i * 0.5 for i in range(30)],
            "Low": [199 + i * 0.5 for i in range(30)],
            "Close": [200.5 + i * 0.5 for i in range(30)],
            "Volume": [1_000_000] * 30,
        }
    )
    fig = charts.price_chart(hist, "AAPL")
    assert len(fig.data) == 1


# ---------------------------------------------------------------------------
# Phase 2: performance.py -- daily/cumulative return, Sharpe
# ---------------------------------------------------------------------------
@pytest.fixture
def price_series() -> pd.Series:
    return pd.Series([100, 102, 101, 105], index=pd.date_range("2026-01-01", periods=4))


def test_daily_return_drops_leading_nan_and_matches_hand_calc(price_series):
    returns = performance.daily_return(price_series)
    assert len(returns) == 3
    assert returns.iloc[0] == pytest.approx(0.02)
    assert returns.iloc[1] == pytest.approx(101 / 102 - 1)


def test_cumulative_return_telescopes_correctly(price_series):
    returns = performance.daily_return(price_series)
    cum = performance.cumulative_return(returns)
    # cum.iloc[0] is day1->day2 (one period); cum.iloc[-1] is day1->day4 (full span)
    assert cum.iloc[0] == pytest.approx(0.02)
    assert cum.iloc[1] == pytest.approx(101 / 100 - 1)
    assert cum.iloc[-1] == pytest.approx(105 / 100 - 1)


def test_sharpe_ratio_zero_for_degenerate_inputs():
    assert performance.sharpe_ratio(pd.Series([0.01, 0.01, 0.01])) == 0.0  # zero volatility
    assert performance.sharpe_ratio(pd.Series(dtype=float)) == 0.0  # empty


def test_sharpe_ratio_matches_manual_calculation():
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.001, 0.01, 252))
    expected = (returns.mean() / returns.std()) * np.sqrt(252)
    assert performance.sharpe_ratio(returns) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Phase 2: performance.py -- benchmark_comparison / tracking_error / alpha
# ---------------------------------------------------------------------------
@pytest.fixture
def aligned_returns():
    dates = pd.date_range("2026-01-01", periods=5)
    portfolio_returns = pd.Series([0.01, 0.02, -0.01, 0.015, 0.005], index=dates)
    benchmark_returns = pd.Series([0.005, 0.01, -0.005, 0.01, 0.0], index=dates)
    return portfolio_returns, benchmark_returns


def test_benchmark_comparison_aligns_and_computes_excess_return(aligned_returns):
    portfolio_returns, benchmark_returns = aligned_returns
    comparison = performance.benchmark_comparison(portfolio_returns, benchmark_returns)
    assert len(comparison) == 5
    assert comparison["excess_return"].iloc[0] == pytest.approx(0.005)
    expected_final_cum = (1.01 * 1.02 * 0.99 * 1.015 * 1.005) - 1
    assert comparison["portfolio_cum_return"].iloc[-1] == pytest.approx(expected_final_cum)


def test_benchmark_comparison_inner_joins_mismatched_date_ranges(aligned_returns):
    portfolio_returns, _ = aligned_returns
    longer_benchmark = pd.Series(
        [0.005, 0.01, -0.005, 0.01, 0.0, 0.02], index=pd.date_range("2026-01-01", periods=6)
    )
    comparison = performance.benchmark_comparison(portfolio_returns, longer_benchmark)
    assert len(comparison) == 5  # the extra benchmark-only date is dropped, not zero-filled


def test_benchmark_comparison_empty_inputs_do_not_crash():
    comparison = performance.benchmark_comparison(pd.Series(dtype=float), pd.Series(dtype=float))
    assert comparison.empty
    assert performance.tracking_error(comparison) == 0.0
    assert performance.annualized_alpha(comparison) == 0.0


def test_tracking_error_and_alpha_match_manual_calc(aligned_returns):
    portfolio_returns, benchmark_returns = aligned_returns
    comparison = performance.benchmark_comparison(portfolio_returns, benchmark_returns)
    expected_te = comparison["excess_return"].std() * np.sqrt(252)
    expected_alpha = comparison["excess_return"].mean() * 252
    assert performance.tracking_error(comparison) == pytest.approx(expected_te)
    assert performance.annualized_alpha(comparison) == pytest.approx(expected_alpha)


def test_realized_pnl_handles_truly_columnless_empty_dataframe():
    """Regression test for a real bug: pd.DataFrame() has no columns at
    all (unlike an empty-but-correctly-columned frame, tested separately
    above), so _simulate_fifo's .sort_values("date") KeyErrors without an
    explicit empty-check guard -- same class of issue as Phase 1's
    get_quotes() columnless-DataFrame bug. This replaces an earlier test
    that asserted realized_pnl raised NotImplementedError -- that was
    correct until realized_pnl got implemented, at which point its own
    docstring said to update it rather than leave a stale assertion."""
    assert performance.realized_pnl(pd.DataFrame()) == 0.0
    assert performance.compute_realized_pnl_by_ticker(pd.DataFrame()).empty
    assert performance.compute_open_positions(pd.DataFrame()).empty


# ---------------------------------------------------------------------------
# Phase 2: portfolio.py -- portfolio_nav_history
# ---------------------------------------------------------------------------
@pytest.fixture
def nav_holdings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["FAKE_A", "FAKE_B", "CASH"],
            "shares": [10, 5, 1],
            "avg_cost": [100, 200, 1000],
            "asset_class": ["Equity", "Equity", "Cash"],
        }
    )


def test_portfolio_nav_history_matches_hand_calc(nav_holdings):
    dates = pd.date_range("2026-01-01", periods=3)
    price_histories = {
        "FAKE_A": pd.Series([100, 102, 105], index=dates),
        "FAKE_B": pd.Series([200, 198, 202], index=dates),
    }
    nav = portfolio.portfolio_nav_history(nav_holdings, price_histories)
    # day1: 10*100 + 5*200 + 1000 cash = 3000; day2: 1020+990+1000=3010; day3: 1050+1010+1000=3060
    assert list(nav.values) == [3000, 3010, 3060]


def test_portfolio_nav_history_excludes_ticker_with_no_history(nav_holdings):
    dates = pd.date_range("2026-01-01", periods=3)
    price_histories = {"FAKE_A": pd.Series([100, 102, 105], index=dates)}  # FAKE_B missing
    nav = portfolio.portfolio_nav_history(nav_holdings, price_histories)
    # NAV = FAKE_A position + cash only: 2000, 2020, 2050
    assert list(nav.values) == [2000, 2020, 2050]


def test_portfolio_nav_history_inner_joins_mismatched_dates(nav_holdings):
    dates3 = pd.date_range("2026-01-01", periods=3)
    price_histories = {
        "FAKE_A": pd.Series([100, 102, 105], index=dates3),
        "FAKE_B": pd.Series([200, 198], index=dates3[:2]),  # missing day 3
    }
    nav = portfolio.portfolio_nav_history(nav_holdings, price_histories)
    assert len(nav) == 2  # day 3 dropped since FAKE_B has no price that day
    assert nav.iloc[0] == 3000


def test_portfolio_nav_history_empty_when_no_data_at_all(nav_holdings):
    assert portfolio.portfolio_nav_history(nav_holdings, {}).empty
    empty_series_dict = {"FAKE_A": pd.Series(dtype=float), "FAKE_B": pd.Series(dtype=float)}
    assert portfolio.portfolio_nav_history(nav_holdings, empty_series_dict).empty


# ---------------------------------------------------------------------------
# Phase 2: charts.py -- cumulative_return_overlay
# ---------------------------------------------------------------------------
def test_cumulative_return_overlay_builds(aligned_returns):
    portfolio_returns, benchmark_returns = aligned_returns
    comparison = performance.benchmark_comparison(portfolio_returns, benchmark_returns)
    fig = charts.cumulative_return_overlay(comparison, "S&P 500")
    assert len(fig.data) == 2
    assert fig.data[0].name == "Portfolio"
    assert fig.data[1].name == "S&P 500"


# ---------------------------------------------------------------------------
# Phase 3: risk.py -- rolling_volatility / rolling_returns
# ---------------------------------------------------------------------------
def test_rolling_volatility_matches_manual_calc_and_nan_prefix():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.001, 0.01, 60))
    rv = risk.rolling_volatility(returns, window=21)
    manual = returns.rolling(21).std() * np.sqrt(252)
    assert (rv.dropna() == manual.dropna()).all()
    assert rv.iloc[:20].isna().all()
    assert rv.iloc[20:].notna().all()


def test_rolling_returns_matches_hand_calc():
    prices = pd.Series([100, 105, 110, 99, 120], index=pd.date_range("2026-01-01", periods=5))
    rr = risk.rolling_returns(prices, window=2)
    assert rr.iloc[2] == pytest.approx(110 / 100 - 1)  # idx2 vs idx0
    assert rr.iloc[4] == pytest.approx(120 / 110 - 1)  # idx4 vs idx2 (2 positions back)
    assert rr.iloc[:2].isna().all()


# ---------------------------------------------------------------------------
# Phase 3: risk.py -- portfolio_beta
# ---------------------------------------------------------------------------
def test_portfolio_beta_recovers_exact_construction():
    rng = np.random.default_rng(1)
    market = pd.Series(rng.normal(0.0, 0.01, 200))
    asset = market * 2.0  # zero idiosyncratic noise -> beta must be exactly 2
    assert risk.portfolio_beta(asset, market) == pytest.approx(2.0)


def test_portfolio_beta_nan_for_near_zero_variance_market():
    """Regression test for a real bug: `var() == 0` never fires because
    floating-point variance of constant data is ~1e-36, not exactly 0.0 --
    confirmed empirically during development, not just in theory. The
    epsilon-based guard (1e-12) is what actually catches this case."""
    constant_market = pd.Series([0.01] * 10)
    rng = np.random.default_rng(2)
    some_asset = pd.Series(rng.normal(0, 0.01, 10))
    assert pd.isna(risk.portfolio_beta(some_asset, constant_market))


def test_portfolio_beta_nan_for_no_overlap():
    a = pd.Series([0.01], index=[0])
    b = pd.Series([0.01], index=[99])
    assert pd.isna(risk.portfolio_beta(a, b))


def test_portfolio_beta_reasonable_for_realistic_noisy_data():
    rng = np.random.default_rng(3)
    market = pd.Series(rng.normal(0.0005, 0.01, 100))
    asset = 1.3 * market + rng.normal(0, 0.005, 100)
    beta = risk.portfolio_beta(asset, market)
    assert 0.8 < beta < 1.8  # noisy construction, not exact -- wide but meaningful bound


# ---------------------------------------------------------------------------
# Phase 3: risk.py -- build_returns_frame / correlation_matrix
# ---------------------------------------------------------------------------
def test_correlation_matrix_diagonal_and_known_relationships():
    rng = np.random.default_rng(4)
    dates = pd.date_range("2026-01-01", periods=50)
    base_prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 50)), index=dates)
    price_histories = {
        "PERFECT_POS": base_prices,
        "PERFECT_NEG": 100 * (base_prices.iloc[0] / base_prices),  # inverse relationship
    }
    frame = risk.build_returns_frame(price_histories)
    assert frame.shape[1] == 2
    corr = risk.correlation_matrix(frame)
    assert corr.loc["PERFECT_POS", "PERFECT_POS"] == pytest.approx(1.0)
    assert corr.loc["PERFECT_POS", "PERFECT_NEG"] < -0.9
    assert corr.loc["PERFECT_POS", "PERFECT_NEG"] == pytest.approx(corr.loc["PERFECT_NEG", "PERFECT_POS"])


def test_build_returns_frame_excludes_missing_tickers():
    rng = np.random.default_rng(5)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 30)), index=pd.date_range("2026-01-01", periods=30))
    frame = risk.build_returns_frame({"A": pd.Series(dtype=float), "B": prices})
    assert frame.shape[1] == 1
    assert "B" in frame.columns


def test_correlation_matrix_empty_input_does_not_crash():
    assert risk.correlation_matrix(risk.build_returns_frame({})).empty


# ---------------------------------------------------------------------------
# Phase 3: risk.py -- max_drawdown
# ---------------------------------------------------------------------------
def test_max_drawdown_matches_hand_calc():
    # 100 -> 120 (peak) -> 90 (25% down from peak) -> 110 (partial recovery)
    prices = pd.Series([100, 120, 90, 110], index=pd.date_range("2026-01-01", periods=4))
    cum = performance.cumulative_return(performance.daily_return(prices))
    dd = risk.max_drawdown(cum)
    assert dd.min() == pytest.approx(90 / 120 - 1)
    assert (dd <= 1e-9).all()  # never positive


def test_max_drawdown_zero_at_new_high():
    prices = pd.Series([100, 80, 130], index=pd.date_range("2026-01-01", periods=3))
    dd = risk.max_drawdown(performance.cumulative_return(performance.daily_return(prices)))
    assert dd.iloc[-1] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Phase 3: risk.py -- value_at_risk
# ---------------------------------------------------------------------------
def test_value_at_risk_reports_positive_loss_magnitude():
    returns = pd.Series(np.linspace(-0.10, 0.10, 1000))
    var_95 = risk.value_at_risk(returns, confidence=0.95)
    assert var_95 > 0
    assert var_95 == pytest.approx(-returns.quantile(0.05))


def test_value_at_risk_99_more_severe_than_95():
    returns = pd.Series(np.linspace(-0.10, 0.10, 1000))
    assert risk.value_at_risk(returns, 0.99) > risk.value_at_risk(returns, 0.95)


def test_value_at_risk_nan_for_empty_series():
    assert pd.isna(risk.value_at_risk(pd.Series(dtype=float)))


# ---------------------------------------------------------------------------
# Phase 3: charts.py -- new chart builders
# ---------------------------------------------------------------------------
def test_rolling_metric_chart_builds():
    rng = np.random.default_rng(6)
    returns = pd.Series(rng.normal(0.001, 0.01, 60))
    rv = risk.rolling_volatility(returns, window=21).dropna()
    fig = charts.rolling_metric_chart(rv, "Rolling 21-Day Volatility")
    assert len(fig.data) == 1


def test_drawdown_chart_builds():
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.001, 0.01, 60))
    dd = risk.max_drawdown(performance.cumulative_return(returns))
    fig = charts.drawdown_chart(dd)
    assert len(fig.data) == 1


def test_correlation_heatmap_builds():
    rng = np.random.default_rng(8)
    dates = pd.date_range("2026-01-01", periods=40)
    a = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 40)), index=dates)
    b = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 40)), index=dates)
    corr = risk.correlation_matrix(risk.build_returns_frame({"A": a, "B": b}))
    fig = charts.correlation_heatmap(corr)
    assert fig.data[0].z.shape == (2, 2)


# ---------------------------------------------------------------------------
# Phase 4: watchlists.py -- pure CRUD functions
# ---------------------------------------------------------------------------
@pytest.fixture
def base_watchlists() -> dict:
    return {"Tech": ["AAPL", "MSFT"]}


def test_create_watchlist_normalizes_input(base_watchlists):
    updated = watchlists_module.create_watchlist(base_watchlists, "Energy", ["xom", " jnj ", "xom"])
    assert updated["Energy"] == ["XOM", "JNJ"]  # case/whitespace/dupe normalized
    assert "Energy" not in base_watchlists  # input not mutated


def test_create_watchlist_rejects_duplicate_name(base_watchlists):
    with pytest.raises(ValueError):
        watchlists_module.create_watchlist(base_watchlists, "Tech", ["NVDA"])


def test_create_watchlist_rejects_empty_name(base_watchlists):
    with pytest.raises(ValueError):
        watchlists_module.create_watchlist(base_watchlists, "   ", ["NVDA"])


def test_create_watchlist_rejects_empty_tickers(base_watchlists):
    with pytest.raises(ValueError):
        watchlists_module.create_watchlist(base_watchlists, "Empty", [])


def test_update_watchlist_replaces_tickers(base_watchlists):
    updated = watchlists_module.update_watchlist(base_watchlists, "Tech", ["nvda", "amd"])
    assert updated["Tech"] == ["NVDA", "AMD"]
    assert base_watchlists["Tech"] == ["AAPL", "MSFT"]  # input not mutated


def test_update_watchlist_rejects_nonexistent_name(base_watchlists):
    with pytest.raises(ValueError):
        watchlists_module.update_watchlist(base_watchlists, "Nonexistent", ["X"])


def test_delete_watchlist_removes_entry(base_watchlists):
    updated = watchlists_module.delete_watchlist(base_watchlists, "Tech")
    assert "Tech" not in updated
    assert "Tech" in base_watchlists  # input not mutated


def test_delete_watchlist_is_idempotent_noop_for_missing_name(base_watchlists):
    assert watchlists_module.delete_watchlist(base_watchlists, "Nonexistent") == base_watchlists


# ---------------------------------------------------------------------------
# Phase 4: watchlists.py -- file-based persistence (uses tmp_path, never
# touches the real data/watchlists.json)
# ---------------------------------------------------------------------------
def test_first_load_seeds_defaults_and_writes_file(tmp_path):
    path = str(tmp_path / "watchlists.json")
    loaded = watchlists_module.load_watchlists(path)
    assert loaded == watchlists_module.DEFAULT_WATCHLISTS
    assert (tmp_path / "watchlists.json").exists()


def test_save_then_load_round_trips_exactly(tmp_path):
    path = str(tmp_path / "watchlists.json")
    custom = {"MyList": ["TSLA", "RIVN"]}
    watchlists_module.save_watchlists(custom, path)
    assert watchlists_module.load_watchlists(path) == custom


def test_corrupt_json_falls_back_to_defaults(tmp_path):
    path = tmp_path / "watchlists.json"
    path.write_text("{not valid json!!")
    assert watchlists_module.load_watchlists(str(path)) == watchlists_module.DEFAULT_WATCHLISTS


def test_empty_dict_in_file_falls_back_to_defaults(tmp_path):
    path = tmp_path / "watchlists.json"
    path.write_text("{}")
    assert watchlists_module.load_watchlists(str(path)) == watchlists_module.DEFAULT_WATCHLISTS


# ---------------------------------------------------------------------------
# Phase 4: market_data.py -- get_curated_news (dedup, sort, relative time)
# ---------------------------------------------------------------------------
NEWS_NOW = pd.Timestamp("2026-07-12T12:00:00Z")


def _fake_news_fetch(ticker, limit=5):
    catalog = {
        "AAPL": [
            {"title": "Market-wide rally on rate cut hopes", "url": "https://ex.com/rally", "publisher": "Reuters", "published": "2026-07-12T10:00:00Z"},
            {"title": "Apple unveils new chip", "url": "https://ex.com/apple-chip", "publisher": "Bloomberg", "published": "2026-07-12T08:00:00Z"},
        ],
        "MSFT": [
            {"title": "Market-wide rally on rate cut hopes", "url": "https://ex.com/rally", "publisher": "Reuters", "published": "2026-07-12T10:00:00Z"},
            {"title": "Microsoft cloud revenue beats", "url": "https://ex.com/msft-cloud", "publisher": "WSJ", "published": "2026-07-11T09:00:00Z"},
        ],
        "JPM": [
            {"title": "Old stale story with bad timestamp", "url": "https://ex.com/stale", "publisher": "X", "published": "not-a-real-date"},
        ],
        "EMPTY": [],
    }
    return catalog.get(ticker, [])[:limit]


def test_curated_news_dedups_story_shared_across_tickers():
    items = market_data.get_curated_news(["AAPL", "MSFT", "JPM"], fetch=_fake_news_fetch, now=NEWS_NOW)
    assert len(items) == 4  # 5 raw items, 1 duplicate ("rally" from both AAPL and MSFT)
    rally = next(i for i in items if "rally" in i["title"])
    assert set(rally["tickers"]) == {"AAPL", "MSFT"}


def test_curated_news_sorts_most_recent_first_and_unparseable_last():
    items = market_data.get_curated_news(["AAPL", "MSFT", "JPM"], fetch=_fake_news_fetch, now=NEWS_NOW)
    assert items[0]["title"] == "Market-wide rally on rate cut hopes"
    assert items[-1]["title"] == "Old stale story with bad timestamp"


def test_curated_news_relative_time_formatting():
    items = market_data.get_curated_news(["AAPL", "MSFT", "JPM"], fetch=_fake_news_fetch, now=NEWS_NOW)
    rally = next(i for i in items if "rally" in i["title"])
    assert rally["relative_time"] == "2h ago"
    cloud = next(i for i in items if "cloud" in i["title"])
    assert cloud["relative_time"] == "1d ago"
    stale = next(i for i in items if "stale" in i["title"])
    assert stale["relative_time"] == ""  # unparseable timestamp -> blank, not "NaT ago"


def test_curated_news_total_limit_caps_output():
    items = market_data.get_curated_news(["AAPL", "MSFT", "JPM"], fetch=_fake_news_fetch, now=NEWS_NOW, total_limit=2)
    assert len(items) == 2


def test_curated_news_empty_ticker_does_not_crash():
    assert market_data.get_curated_news(["EMPTY"], fetch=_fake_news_fetch, now=NEWS_NOW) == []


def test_curated_news_dedups_by_title_when_url_missing():
    def fetch_no_url(ticker, limit=5):
        return [{"title": "Same headline no link", "url": None, "publisher": "Wire", "published": "2026-07-12T11:00:00Z"}]
    items = market_data.get_curated_news(["A", "B"], fetch=fetch_no_url, now=NEWS_NOW)
    assert len(items) == 1
    assert set(items[0]["tickers"]) == {"A", "B"}


# ---------------------------------------------------------------------------
# Phase 2b: realized_pnl -- FIFO lot matching
# ---------------------------------------------------------------------------
def _txn(date, ticker, side, shares, price):
    return {"date": pd.Timestamp(date), "ticker": ticker, "side": side, "shares": shares, "price": price}


def test_realized_pnl_matches_hand_calc_across_gain_and_loss():
    """Uses the actual shipped data/transactions.csv -- also serves as a
    regression check that nobody edits that file without noticing it
    breaks these specific hand-verified numbers."""
    txns = transactions_module.load_transactions()
    by_ticker = performance.compute_realized_pnl_by_ticker(txns).set_index("ticker")
    assert by_ticker.loc["AAPL", "realized_pnl"] == pytest.approx(20 * (205.00 - 150.00))  # +1100, gain
    assert by_ticker.loc["MSFT", "realized_pnl"] == pytest.approx(15 * (340.00 - 295.00))  # +675, gain
    assert by_ticker.loc["JPM", "realized_pnl"] == pytest.approx(15 * (125.00 - 139.80))   # -222, loss
    assert performance.realized_pnl(txns) == pytest.approx(1100 + 675 - 222)


def test_transactions_csv_reconciles_exactly_with_sample_portfolio():
    """The two data files are independent inputs describing the same book
    -- this is how that claim gets verified, not just asserted. If someone
    edits one file without the other, this test is what catches it."""
    txns = transactions_module.load_transactions()
    implied = performance.compute_open_positions(txns).set_index("ticker").sort_index()
    actual = portfolio.load_sample_portfolio()
    actual = actual[actual["ticker"] != "CASH"].set_index("ticker")[["shares", "avg_cost"]].sort_index()
    assert (implied["shares"] - actual["shares"]).abs().max() < 1e-9
    assert (implied["avg_cost"] - actual["avg_cost"]).abs().max() < 1e-6


def test_realized_pnl_oversell_raises_value_error():
    """Long-only model: selling more than is currently held means the
    input data is inconsistent, not something to silently clamp."""
    txns = pd.DataFrame([
        _txn("2025-01-01", "TEST", "BUY", 10, 100.0),
        _txn("2025-02-01", "TEST", "SELL", 15, 110.0),
    ])
    with pytest.raises(ValueError):
        performance.realized_pnl(txns)


def test_realized_pnl_unknown_side_raises_value_error():
    txns = pd.DataFrame([_txn("2025-01-01", "TEST", "SHORT", 10, 100.0)])
    with pytest.raises(ValueError):
        performance.realized_pnl(txns)


def test_realized_pnl_empty_transactions_is_zero_not_a_crash():
    empty = pd.DataFrame(columns=["date", "ticker", "side", "shares", "price"])
    assert performance.realized_pnl(empty) == 0.0
    assert performance.compute_realized_pnl_by_ticker(empty).empty
    assert performance.compute_open_positions(empty).empty


def test_buy_only_ticker_has_no_realized_pnl_but_shows_in_open_positions():
    txns = pd.DataFrame([_txn("2025-01-01", "HOLD", "BUY", 10, 100.0)])
    assert performance.compute_realized_pnl_by_ticker(txns).empty
    open_pos = performance.compute_open_positions(txns)
    assert open_pos.iloc[0]["shares"] == 10
    assert open_pos.iloc[0]["avg_cost"] == 100.0


def test_fully_closed_position_realized_correctly_and_absent_from_open_positions():
    txns = pd.DataFrame([
        _txn("2025-01-01", "CLOSED", "BUY", 10, 100.0),
        _txn("2025-02-01", "CLOSED", "SELL", 10, 120.0),
    ])
    assert performance.realized_pnl(txns) == pytest.approx(200.0)
    assert performance.compute_open_positions(txns).empty


def test_single_sell_spanning_two_lots_matches_fifo_correctly():
    """The trickiest case: one SELL that fully consumes lot 1 and continues
    into lot 2 within the same transaction."""
    txns = pd.DataFrame([
        _txn("2025-01-01", "MULTI", "BUY", 10, 100.0),
        _txn("2025-02-01", "MULTI", "BUY", 10, 120.0),
        _txn("2025-03-01", "MULTI", "SELL", 15, 150.0),
    ])
    # FIFO: 10 @ 100 -> pnl 500, then 5 @ 120 -> pnl 150 = 650 total
    assert performance.realized_pnl(txns) == pytest.approx(650.0)
    remaining = performance.compute_open_positions(txns)
    assert remaining.iloc[0]["shares"] == 5
    assert remaining.iloc[0]["avg_cost"] == pytest.approx(120.0)


def test_load_transactions_rejects_missing_columns():
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("date,ticker,shares\n2025-01-01,AAPL,10\n")  # missing side, price
        path = f.name
    with pytest.raises(ValueError):
        transactions_module.load_transactions(path)


def test_load_transactions_rejects_invalid_side():
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("date,ticker,side,shares,price\n2025-01-01,AAPL,HOLD,10,100.0\n")
        path = f.name
    with pytest.raises(ValueError):
        transactions_module.load_transactions(path)


# ---------------------------------------------------------------------------
# Watchlist sidebar -- interactive state-management regression test
# ---------------------------------------------------------------------------
def test_watchlist_sidebar_full_interaction_sequence(tmp_path, monkeypatch):
    """
    Exercises the actual widget interaction sequence (create, manual
    switch, edit+save, delete, no-op-rerun stability, validation, last-
    watchlist protection) via streamlit.testing.v1.AppTest against the
    sidebar fixture -- not just the underlying pure functions, which are
    covered separately above.

    This is a real regression test for a real bug caught during
    development: st.selectbox's index= parameter only applies on a
    widget's FIRST render, so a naive "set index= from a tracked
    variable" pattern silently fails to visually update the widget after
    a programmatic change (e.g. auto-switching to a newly created
    watchlist) -- session_state was correct, the displayed selection
    wasn't. A first attempted fix (sync the widget's key to the tracked
    variable at the top of every run) introduced a DIFFERENT bug: it
    couldn't distinguish "user just changed this" from "app wants to
    override this," so it silently clobbered manual selections. The
    working fix is a one-shot pending-override flag, consumed before the
    widget renders on the next run -- this test would fail under either
    of the two earlier (buggy) implementations.
    """
    watchlists_path = tmp_path / "watchlists.json"
    monkeypatch.setenv("TEST_WATCHLISTS_PATH", str(watchlists_path))

    fixture_path = str(Path(__file__).resolve().parent / "fixtures" / "watchlist_sidebar_fixture.py")
    at = AppTest.from_file(fixture_path, default_timeout=30)

    at.run()
    assert not at.exception
    assert at.selectbox[0].value == "Diversified"

    # Create -> should auto-switch to the new watchlist
    at.text_input(key="new_watchlist_name_input").input("MyTest")
    at.text_input(key="new_watchlist_tickers_input").input("tsla, RIVN, rivn")
    at.button(key="create_watchlist_btn").click()
    at.run()
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == "MyTest"
    assert at.text_area(key="tickers_input__MyTest").value == "TSLA, RIVN"  # normalized + deduped

    # Manual switch must be respected, not clobbered by any leftover sync logic
    at.selectbox[0].select("Tech")
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == "Tech"
    assert "META" in at.text_area(key="tickers_input__Tech").value

    # Edit + Save
    at.text_area(key="tickers_input__Tech").input("AAPL, MSFT, TSLA")
    at.run()
    save_buttons = [b for b in at.button if "Save to" in b.label]
    assert len(save_buttons) == 1
    save_buttons[0].click()
    at.run()
    at.run()
    assert not at.exception
    assert at.text_area(key="tickers_input__Tech").value == "AAPL, MSFT, TSLA"

    # Delete -> should auto-switch away from the deleted watchlist
    at.selectbox[0].select("MyTest")
    at.run()
    delete_buttons = [b for b in at.button if "Delete" in b.label]
    delete_buttons[0].click()
    at.run()
    at.run()
    assert not at.exception
    assert "MyTest" not in at.selectbox[0].options
    assert at.selectbox[0].value in at.selectbox[0].options

    # Stability: a rerun with no interaction must not drift the selection
    at.selectbox[0].select("Diversified")
    at.run()
    at.run()
    assert at.selectbox[0].value == "Diversified"

    # Empty-name validation shows st.error, not a crash
    at.text_input(key="new_watchlist_name_input").input("   ")
    at.text_input(key="new_watchlist_tickers_input").input("NVDA")
    at.button(key="create_watchlist_btn").click()
    at.run()
    assert not at.exception
    assert len(at.error) > 0

    # Deleting down to the last watchlist hides the delete button
    at.selectbox[0].select("Tech")
    at.run()
    tech_delete = [b for b in at.button if "Delete" in b.label]
    tech_delete[0].click()
    at.run()
    at.run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 1
    assert len([b for b in at.button if "Delete" in b.label]) == 0
