"""
Market data layer.

Every yfinance call in the app goes through this module and nowhere else.
That's a deliberate boundary: yfinance is an unofficial wrapper around
Yahoo's internal endpoints (delayed 15-20 min intraday, and rate-limited if
hit too often -- see YFRateLimitError below). Keeping the provider isolated
here means swapping in Alpaca, Polygon, or IBKR later touches one file, not
the whole app.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

from src import config


@st.cache_data(ttl=config.QUOTE_CACHE_TTL_SECONDS, show_spinner=False)
def get_quotes(tickers: list[str]) -> pd.DataFrame:
    """
    Current-session quote snapshot for each ticker.

    Uses Ticker.fast_info rather than the full .info dict -- fast_info is a
    lighter-weight scrape that only pulls the price/volume fields we need,
    so it's quicker and less likely to trip a rate limit than fetching the
    full fundamentals payload per ticker.

    Returns columns: ticker, last_price, previous_close, change, change_pct, volume
    Rows for tickers that fail to fetch are silently dropped (see `failed`
    logged to session_state so the UI can surface a warning banner).
    """
    quotable = [t for t in tickers if t not in config.NO_QUOTE_TICKERS]
    rows, failed = [], []

    for ticker in quotable:
        try:
            fi = yf.Ticker(ticker).fast_info
            last_price = fi.get("last_price")
            prev_close = fi.get("previous_close") or fi.get("regular_market_previous_close")
            if last_price is None or prev_close is None:
                failed.append(ticker)
                continue
            change = last_price - prev_close
            change_pct = (change / prev_close * 100) if prev_close else 0.0
            rows.append(
                {
                    "ticker": ticker,
                    "last_price": round(float(last_price), 2),
                    "previous_close": round(float(prev_close), 2),
                    "change": round(float(change), 2),
                    "change_pct": round(float(change_pct), 2),
                    "volume": fi.get("last_volume"),
                }
            )
        except YFRateLimitError:
            failed.append(ticker)
            st.session_state["_rate_limited"] = True
        except Exception:
            failed.append(ticker)

    st.session_state["_failed_quotes"] = failed

    # Explicit columns matter here: pd.DataFrame([]) has NO columns at all,
    # which breaks any downstream `.merge(..., on="ticker")` with a bare
    # KeyError instead of degrading to NaN quotes. This path is real, not
    # theoretical -- it's exactly what happens under a full rate-limit lockout.
    columns = ["ticker", "last_price", "previous_close", "change", "change_pct", "volume"]
    return pd.DataFrame(rows, columns=columns)


@st.cache_data(ttl=config.HISTORY_CACHE_TTL_SECONDS, show_spinner=False)
def get_historical(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """
    OHLCV history for one ticker. `period` e.g. '1mo','6mo','1y','5y';
    `interval` e.g. '1d','1wk'. See yfinance docs for the full grid --
    not every period/interval combination is valid (e.g. intraday intervals
    cap out at ~60d of history on the free endpoint).
    """
    try:
        hist = yf.Ticker(ticker).history(period=period, interval=interval)
        hist = hist.reset_index()
        return hist
    except YFRateLimitError:
        st.session_state["_rate_limited"] = True
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def get_close_series(ticker: str, period: str = "6mo") -> pd.Series:
    """
    Historical daily Close prices for one ticker as a date-indexed Series.
    Thin convenience wrapper around get_historical() for callers that just
    want a price series for return calculations (Phase 2 performance
    analytics), not the full OHLCV frame that charts.price_chart() needs.

    Not separately cached: get_historical() underneath already is, so this
    reshape is cheap on every call regardless of cache hit/miss.
    """
    hist = get_historical(ticker, period=period, interval="1d")
    if hist.empty or "Close" not in hist.columns:
        return pd.Series(dtype=float, name=ticker)
    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
    series = hist.set_index(date_col)["Close"]
    series.name = ticker
    return series


@st.cache_data(ttl=config.SECTOR_CACHE_TTL_SECONDS, show_spinner=False)
def get_sector(ticker: str) -> str:
    """
    Sector classification for one ticker. Config overrides (for ETFs/cash,
    where yfinance's own classification is unreliable or absent) always win
    before a live lookup is attempted.
    """
    if ticker in config.SECTOR_OVERRIDES:
        return config.SECTOR_OVERRIDES[ticker]
    try:
        info = yf.Ticker(ticker).info
        return info.get("sector") or "Unclassified"
    except Exception:
        return "Unclassified"


def _parse_news_item(raw: dict) -> dict | None:
    """
    Normalize one raw yfinance news item into {title, url, publisher, published}.

    yfinance's `.news` nests everything under a `content` key whose exact
    shape has shifted across releases (this is a scrape of Yahoo's internal
    endpoint, not a documented API). Every field access below is defensive
    on purpose -- a missing sub-key should drop that one field, not crash
    the News tab.
    """
    content = raw.get("content") or raw
    title = content.get("title")
    if not title:
        return None
    url = (
        (content.get("canonicalUrl") or {}).get("url")
        or (content.get("clickThroughUrl") or {}).get("url")
    )
    publisher = (content.get("provider") or {}).get("displayName", "Unknown source")
    published = content.get("pubDate") or content.get("displayTime")
    return {"title": title, "url": url, "publisher": publisher, "published": published}


@st.cache_data(ttl=config.NEWS_CACHE_TTL_SECONDS, show_spinner=False)
def get_news(ticker: str, limit: int = 5) -> list[dict]:
    """
    Headline feed for one ticker via yfinance's built-in `.news` property.
    Good enough for a demo; a real news desk would want a dedicated feed
    (NewsAPI, Benzinga, a Bloomberg terminal feed) with de-duplication
    across tickers and actual latency guarantees.
    """
    try:
        raw_items = yf.Ticker(ticker).news or []
    except Exception:
        return []

    parsed = [_parse_news_item(item) for item in raw_items]
    return [item for item in parsed if item][:limit]


def _parse_published_time(published_raw) -> pd.Timestamp:
    """
    Best-effort parse of yfinance's published-time field into a tz-aware
    UTC Timestamp. Format isn't documented (it's whatever Yahoo's internal
    endpoint happens to send -- seen both ISO8601 strings and epoch-style
    values across articles), so this leans on pandas' permissive parser
    with errors='coerce' rather than assuming one format and crashing on
    the rest. Returns pd.NaT (not None) on failure so callers can use
    uniform numeric/NaT-aware sort logic instead of a separate None case.
    """
    if published_raw is None:
        return pd.NaT
    return pd.to_datetime(published_raw, errors="coerce", utc=True)


def _relative_time(timestamp: pd.Timestamp, now: pd.Timestamp | None = None) -> str:
    """
    Human-readable relative time ('23m ago', '4h ago', '2d ago'). Returns
    '' for NaT rather than a confusing 'NaT ago'. `now` is an injectable
    parameter (defaults to actual current time) specifically so this is
    testable with a fixed reference time instead of a moving target.
    """
    if pd.isna(timestamp):
        return ""
    if now is None:
        now = pd.Timestamp.now(tz="UTC")
    seconds = (now - timestamp).total_seconds()
    if seconds < 0:
        return "just now"  # guard against minor clock skew
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


def get_curated_news(
    tickers: list[str],
    per_ticker_limit: int = 5,
    total_limit: int = 15,
    fetch=None,
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """
    Unified, de-duplicated, recency-sorted news feed across multiple
    tickers -- richer curation than Phase 1's per-ticker grouped list,
    still built entirely on the free yfinance .news source (no external
    API key required, unlike NewsAPI/Benzinga-style alternatives).

    A story mentioned under multiple watchlist tickers (e.g. a market-wide
    piece touching several names) is shown once, tagged with every ticker
    it came from, instead of once per ticker.

    `fetch` defaults to get_news; tests inject a fake fetcher so this is
    verifiable without a live network dependency -- same dependency-
    injection pattern as portfolio.attach_sectors()'s sector_lookup.
    """
    fetch = fetch or get_news
    seen: dict[str, dict] = {}

    for ticker in tickers:
        for item in fetch(ticker, limit=per_ticker_limit):
            key = item.get("url") or item["title"]
            if key in seen:
                if ticker not in seen[key]["tickers"]:
                    seen[key]["tickers"].append(ticker)
            else:
                merged = dict(item)
                merged["tickers"] = [ticker]
                merged["published_at"] = _parse_published_time(item.get("published"))
                seen[key] = merged

    for item in seen.values():
        item["relative_time"] = _relative_time(item["published_at"], now=now)

    def sort_key(item: dict) -> float:
        ts = item["published_at"]
        return ts.timestamp() if pd.notna(ts) else float("-inf")

    items = sorted(seen.values(), key=sort_key, reverse=True)
    return items[:total_limit]
