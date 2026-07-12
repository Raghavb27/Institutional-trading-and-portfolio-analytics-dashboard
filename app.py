"""
Institutional Trading & Portfolio Analytics Dashboard
Run with: streamlit run app.py

Phase 1: live watchlist, portfolio holdings + P&L, sector/asset allocation.
Phase 2: performance analytics -- returns, benchmark comparison, Sharpe,
and realized P&L via FIFO matching against data/transactions.csv. Built.
Phase 3: risk analytics (volatility, beta, correlation, drawdown, VaR).
Built.
Phase 4: multi-watchlist persistence, curated/deduplicated news feed.
Built. Deployment is documented (README) but not performed from this
environment; screenshots need a real local run.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from src.analytics import performance, risk
from src.data import market_data, portfolio, transactions as transactions_module, watchlists as watchlists_module
from src.visuals import charts

st.set_page_config(
    page_title="Institutional Trading Dashboard",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    div[data-testid="stMetric"] {{
        background-color: {config.COLOR_BG_SECONDARY};
        border: 1px solid {config.COLOR_BORDER};
        border-radius: 4px;
        padding: 12px 16px;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {config.COLOR_TEXT_MUTED};
        text-transform: uppercase;
        font-size: 0.72rem;
        letter-spacing: 0.04em;
    }}
    .stTabs [data-baseweb="tab"] {{
        font-family: {config.FONT_FAMILY};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
if "watchlists" not in st.session_state:
    st.session_state["watchlists"] = watchlists_module.load_watchlists()
if "_active_watchlist" not in st.session_state:
    st.session_state["_active_watchlist"] = next(iter(st.session_state["watchlists"]))

# One-shot override, applied BEFORE the selectbox renders (legal -- the
# widget hasn't been instantiated yet in this run). Handlers further down
# this script (create/delete) can't set st.session_state["_active_watchlist"]
# directly once that widget has already rendered earlier in the same run --
# Streamlit forbids modifying a widget's own key after its own
# instantiation in that run (raises StreamlitAPIException; caught during
# development, not assumed). Queuing the desired value here and consuming
# it next run via st.rerun() is the correct pattern instead. An earlier
# version tracked a separate variable and tried to sync the widget to
# match it every run -- that couldn't distinguish "user just changed this"
# from "app wants to override this" (both looked identical), so a manual
# selection got silently clobbered. This fixes both problems at once.
if "_pending_active_override" in st.session_state:
    override = st.session_state.pop("_pending_active_override")
    if override in st.session_state["watchlists"]:
        st.session_state["_active_watchlist"] = override

with st.sidebar:
    st.markdown("## :material/monitoring: Trading Desk")
    st.caption("Institutional Trading & Portfolio Analytics Dashboard")

    watchlist_names = list(st.session_state["watchlists"].keys())
    active_name = st.selectbox("Active watchlist", options=watchlist_names, key="_active_watchlist")

    saved_tickers = st.session_state["watchlists"][active_name]
    watchlist_input = st.text_area(
        "Tickers",
        value=", ".join(saved_tickers),
        help="Comma-separated. Applies immediately below; use Save to persist it under this watchlist's name.",
        key=f"tickers_input__{active_name}",
    )
    watchlist = watchlists_module.normalize_tickers(watchlist_input.split(","))

    if watchlist != saved_tickers and watchlist:
        if st.button(f":material/save: Save to '{active_name}'", width="stretch"):
            st.session_state["watchlists"] = watchlists_module.update_watchlist(
                st.session_state["watchlists"], active_name, watchlist
            )
            watchlists_module.save_watchlists(st.session_state["watchlists"])
            st.rerun()

    with st.expander(":material/add: New watchlist"):
        new_name = st.text_input("Name", key="new_watchlist_name_input")
        new_tickers_raw = st.text_input("Tickers (comma-separated)", key="new_watchlist_tickers_input")
        if st.button("Create", key="create_watchlist_btn"):
            try:
                new_watchlists = watchlists_module.create_watchlist(
                    st.session_state["watchlists"], new_name, new_tickers_raw.split(",")
                )
                st.session_state["watchlists"] = new_watchlists
                watchlists_module.save_watchlists(new_watchlists)
                st.session_state["_pending_active_override"] = new_name.strip()
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    if len(st.session_state["watchlists"]) > 1:
        if st.button(":material/delete: Delete this watchlist", width="stretch"):
            remaining = watchlists_module.delete_watchlist(st.session_state["watchlists"], active_name)
            st.session_state["watchlists"] = remaining
            watchlists_module.save_watchlists(remaining)
            st.session_state["_pending_active_override"] = next(iter(remaining))
            st.rerun()
    else:
        st.caption("Can't delete the last remaining watchlist.")

    if st.button(":material/refresh: Refresh quotes", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.caption(
        "Data via Yahoo Finance (yfinance). Intraday quotes are delayed "
        "~15-20 min on the free tier -- this is a portfolio-analytics demo, "
        "not a low-latency execution feed. Swappable for a paid feed "
        "(Alpaca / Polygon) via src/data/market_data.py."
    )
    st.caption(
        "Watchlists persist to a local JSON file for local runs. On most "
        "free cloud hosts (Streamlit Community Cloud included) the "
        "filesystem is ephemeral, so this won't reliably survive a "
        "redeploy there -- see README."
    )

    if st.session_state.get("_rate_limited"):
        st.warning("Yahoo Finance rate-limited this session. Some quotes may be stale.", icon=":material/warning:")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("# Institutional Trading & Portfolio Analytics")

tab_watchlist, tab_portfolio, tab_performance, tab_risk, tab_news = st.tabs(
    [
        ":material/monitoring: Market Watchlist",
        ":material/account_balance_wallet: Portfolio",
        ":material/trending_up: Performance",
        ":material/warning: Risk",
        ":material/newspaper: News",
    ]
)

holdings = portfolio.load_sample_portfolio()

# ---------------------------------------------------------------------------
# Tab: Market Watchlist
# ---------------------------------------------------------------------------
with tab_watchlist:
    if not watchlist:
        st.info("Add at least one ticker in the sidebar to populate the watchlist.")
    else:
        quotes = market_data.get_quotes(watchlist)
        failed = st.session_state.get("_failed_quotes", [])

        if failed:
            st.warning(f"Couldn't fetch quotes for: {', '.join(failed)}", icon=":material/error:")

        if quotes.empty:
            st.info("No quotes available right now -- try refreshing in a moment.")
        else:
            display_df = quotes.rename(
                columns={
                    "ticker": "Ticker",
                    "last_price": "Last",
                    "change": "Chg",
                    "change_pct": "Chg %",
                    "volume": "Volume",
                }
            ).drop(columns=["previous_close"])

            styled = display_df.style.map(
                lambda v: f"color: {config.COLOR_GAIN}" if v >= 0 else f"color: {config.COLOR_LOSS}",
                subset=["Chg", "Chg %"],
            ).format({"Last": "${:.2f}", "Chg": "{:+.2f}", "Chg %": "{:+.2f}%", "Volume": "{:,.0f}"})

            st.dataframe(styled, width="stretch", hide_index=True)

            col_select, col_period = st.columns([2, 1])
            selected_ticker = col_select.selectbox("Chart ticker", options=quotes["ticker"].tolist())
            period = col_period.selectbox("Period", options=["1mo", "3mo", "6mo", "1y", "5y"], index=2)

            hist = market_data.get_historical(selected_ticker, period=period)
            if hist.empty:
                st.info(f"No historical data available for {selected_ticker} right now.")
            else:
                st.plotly_chart(charts.price_chart(hist, selected_ticker), width="stretch")

# ---------------------------------------------------------------------------
# Tab: Portfolio
# ---------------------------------------------------------------------------
with tab_portfolio:
    portfolio_tickers = holdings["ticker"].tolist()
    port_quotes = market_data.get_quotes(portfolio_tickers)

    positions = portfolio.compute_positions(holdings, port_quotes)
    positions = portfolio.attach_sectors(positions, market_data.get_sector)
    summary = portfolio.portfolio_summary(positions)

    st.caption("Synthetic sample book -- no brokerage connected. Swap data/sample_portfolio.csv for real holdings, or wire up Alpaca paper trading for live positions.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Market Value", f"${summary['market_value']:,.0f}")
    m2.metric("Cost Basis", f"${summary['cost_basis']:,.0f}")
    m3.metric(
        "Unrealized P&L",
        f"${summary['unrealized_pnl']:,.0f}",
        delta=f"{summary['unrealized_pnl_pct']:.2f}%",
    )
    m4.metric("Positions", summary["position_count"])

    st.markdown("#### Holdings")
    holdings_display = positions.rename(
        columns={
            "ticker": "Ticker",
            "shares": "Shares",
            "avg_cost": "Avg Cost",
            "last_price": "Last",
            "market_value": "Market Value",
            "unrealized_pnl": "Unrealized P&L",
            "unrealized_pnl_pct": "P&L %",
            "asset_class": "Asset Class",
            "sector": "Sector",
        }
    )[["Ticker", "Sector", "Asset Class", "Shares", "Avg Cost", "Last", "Market Value", "Unrealized P&L", "P&L %"]]

    styled_holdings = holdings_display.style.map(
        lambda v: f"color: {config.COLOR_GAIN}" if v >= 0 else f"color: {config.COLOR_LOSS}",
        subset=["Unrealized P&L", "P&L %"],
    ).format(
        {
            "Avg Cost": "${:.2f}",
            "Last": "${:.2f}",
            "Market Value": "${:,.0f}",
            "Unrealized P&L": "${:+,.0f}",
            "P&L %": "{:+.2f}%",
        }
    )
    st.dataframe(styled_holdings, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        sector_alloc = portfolio.compute_allocation(positions, by="sector")
        st.plotly_chart(charts.allocation_donut(sector_alloc, "sector", "Allocation by Sector"), width="stretch")
    with col_b:
        asset_alloc = portfolio.compute_allocation(positions, by="asset_class")
        st.plotly_chart(charts.allocation_donut(asset_alloc, "asset_class", "Allocation by Asset Class"), width="stretch")

    st.plotly_chart(charts.pnl_bar(positions), width="stretch")

# ---------------------------------------------------------------------------
# Tab: Performance (Phase 2)
# ---------------------------------------------------------------------------
with tab_performance:
    st.caption(
        "Reconstructed NAV assuming today's holdings were held constant over the "
        "lookback window -- not actual since-inception performance for the "
        "unrealized figures above. Realized P&L below is different: it comes "
        "from an actual transaction log via FIFO lot matching, so it reflects "
        "real trade history, not a reconstruction."
    )

    perf_period = st.selectbox("Lookback window", options=["3mo", "6mo", "1y"], index=1, key="perf_period")

    equity_tickers = holdings.loc[
        ~holdings["ticker"].isin(config.NO_QUOTE_TICKERS), "ticker"
    ].tolist()

    price_histories = {t: market_data.get_close_series(t, period=perf_period) for t in equity_tickers}
    fetched_ok = [t for t, s in price_histories.items() if not s.empty]
    fetch_failed = [t for t in equity_tickers if t not in fetched_ok]

    if fetch_failed:
        st.warning(f"No price history for: {', '.join(fetch_failed)} -- NAV below excludes them.", icon=":material/error:")

    nav = portfolio.portfolio_nav_history(holdings, price_histories)

    if nav.empty or len(nav) < 2:
        st.info("Not enough price history available right now to compute performance -- try refreshing in a moment.")
    else:
        portfolio_returns = performance.daily_return(nav)
        benchmark_series = market_data.get_close_series(config.BENCHMARK_TICKER, period=perf_period)

        if benchmark_series.empty or len(benchmark_series) < 2:
            st.info(f"No benchmark data available for {config.BENCHMARK_LABEL} right now -- try refreshing.")
        else:
            benchmark_returns = performance.daily_return(benchmark_series)
            comparison = performance.benchmark_comparison(portfolio_returns, benchmark_returns)

            if comparison.empty:
                st.info("Portfolio and benchmark histories don't overlap on any common date -- try a longer lookback window.")
            else:
                sharpe = performance.sharpe_ratio(portfolio_returns)
                te = performance.tracking_error(comparison)
                alpha = performance.annualized_alpha(comparison)

                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Portfolio return", f"{comparison['portfolio_cum_return'].iloc[-1] * 100:+.2f}%")
                p2.metric(f"{config.BENCHMARK_LABEL} return", f"{comparison['benchmark_cum_return'].iloc[-1] * 100:+.2f}%")
                p3.metric("Sharpe (rf=0%)", f"{sharpe:.2f}")
                p4.metric("Ann. alpha / tracking error", f"{alpha * 100:+.2f}% / {te * 100:.2f}%")

                st.plotly_chart(
                    charts.cumulative_return_overlay(comparison, config.BENCHMARK_LABEL),
                    width="stretch",
                )

    st.markdown("#### Realized P&L")
    st.caption("FIFO lot matching against data/transactions.csv -- an actual trade log, not a reconstruction.")
    try:
        txns = transactions_module.load_transactions()
        total_realized = performance.realized_pnl(txns)
        by_ticker = performance.compute_realized_pnl_by_ticker(txns)

        st.metric("Total Realized P&L", f"${total_realized:+,.2f}")

        if not by_ticker.empty:
            display_realized = by_ticker.rename(
                columns={"ticker": "Ticker", "realized_pnl": "Realized P&L", "shares_sold": "Shares Sold"}
            ).sort_values("Realized P&L", ascending=False)
            styled_realized = display_realized.style.map(
                lambda v: f"color: {config.COLOR_GAIN}" if v >= 0 else f"color: {config.COLOR_LOSS}",
                subset=["Realized P&L"],
            ).format({"Realized P&L": "${:+,.2f}", "Shares Sold": "{:.0f}"})
            st.dataframe(styled_realized, width="stretch", hide_index=True)
    except (FileNotFoundError, ValueError) as e:
        st.info(f"Realized P&L unavailable: {e}")

# ---------------------------------------------------------------------------
# Tab: Risk (Phase 3)
# ---------------------------------------------------------------------------
with tab_risk:
    st.caption(
        "Same reconstructed-NAV caveat as Performance: this assumes today's "
        "holdings were held constant over the lookback window, not actual "
        "trade history."
    )

    risk_period = st.selectbox("Lookback window", options=["3mo", "6mo", "1y"], index=1, key="risk_period")

    risk_equity_tickers = holdings.loc[
        ~holdings["ticker"].isin(config.NO_QUOTE_TICKERS), "ticker"
    ].tolist()
    risk_price_histories = {t: market_data.get_close_series(t, period=risk_period) for t in risk_equity_tickers}
    risk_fetch_failed = [t for t, s in risk_price_histories.items() if s.empty]

    if risk_fetch_failed:
        st.warning(f"No price history for: {', '.join(risk_fetch_failed)} -- excluded below.", icon=":material/error:")

    risk_nav = portfolio.portfolio_nav_history(holdings, risk_price_histories)

    if risk_nav.empty or len(risk_nav) < 2:
        st.info("Not enough price history available right now to compute risk metrics -- try refreshing in a moment.")
    else:
        portfolio_returns = performance.daily_return(risk_nav)
        cumulative = performance.cumulative_return(portfolio_returns)
        drawdown = risk.max_drawdown(cumulative)
        var_95 = risk.value_at_risk(portfolio_returns, confidence=0.95)

        benchmark_series = market_data.get_close_series(config.BENCHMARK_TICKER, period=risk_period)
        beta = float("nan")
        if not benchmark_series.empty and len(benchmark_series) >= 2:
            beta = risk.portfolio_beta(portfolio_returns, performance.daily_return(benchmark_series))

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Beta vs Benchmark", f"{beta:.2f}" if pd.notna(beta) else "N/A")
        r2.metric("Max Drawdown", f"{drawdown.min() * 100:.2f}%" if not drawdown.empty else "N/A")
        r3.metric("95% VaR (1-day)", f"{var_95 * 100:.2f}%" if pd.notna(var_95) else "N/A")
        r4.metric("Realized Volatility (ann.)", f"{portfolio_returns.std() * (252 ** 0.5) * 100:.1f}%")

        st.plotly_chart(charts.drawdown_chart(drawdown), width="stretch")

        roll_col1, roll_col2 = st.columns([2, 1])
        metric_choice = roll_col1.selectbox("Rolling metric", options=["Volatility", "Returns"], key="risk_metric_choice")
        window_choice = roll_col2.selectbox("Window (trading days)", options=[21, 63, 252], key="risk_window_choice")

        if metric_choice == "Volatility":
            rolling_series = risk.rolling_volatility(portfolio_returns, window=window_choice).dropna()
            chart_label = f"Rolling {window_choice}-Day Volatility (annualized)"
        else:
            rolling_series = risk.rolling_returns(risk_nav, window=window_choice).dropna()
            chart_label = f"Rolling {window_choice}-Day Return"

        if rolling_series.empty:
            st.info(f"Not enough data for a {window_choice}-day rolling window within this lookback -- try a longer window or a shorter rolling period.")
        else:
            st.plotly_chart(charts.rolling_metric_chart(rolling_series, chart_label), width="stretch")

        st.markdown("#### Correlation Matrix")
        returns_frame = risk.build_returns_frame(risk_price_histories)
        if returns_frame.empty or returns_frame.shape[1] < 2:
            st.info("Not enough overlapping ticker histories to compute a correlation matrix.")
        else:
            corr = risk.correlation_matrix(returns_frame)
            st.plotly_chart(charts.correlation_heatmap(corr), width="stretch")

# ---------------------------------------------------------------------------
# Tab: News
# ---------------------------------------------------------------------------
with tab_news:
    st.caption(
        "Unified feed across your active watchlist -- de-duplicated (a story "
        "mentioned under multiple tickers shows once, tagged with all of "
        "them) and sorted by recency. Still built on yfinance's free .news "
        "source, not a dedicated news API."
    )
    news_tickers = watchlist[:8]
    news_items = market_data.get_curated_news(news_tickers, per_ticker_limit=5, total_limit=20)

    if not news_items:
        st.info("No headlines available right now -- try refreshing, or this may be rate-limited (see sidebar).")
    else:
        for item in news_items:
            tag_str = " ".join(f"`{t}`" for t in item["tickers"])
            time_str = f" · {item['relative_time']}" if item["relative_time"] else ""
            title = item["title"]
            headline = f"[{title}]({item['url']})" if item.get("url") else title
            st.markdown(
                f"{tag_str}  \n"
                f"**{headline}**  \n"
                f"<span style='color:{config.COLOR_TEXT_MUTED}'>{item.get('publisher', '')}{time_str}</span>",
                unsafe_allow_html=True,
            )
            st.divider()
