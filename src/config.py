"""
Central configuration for the Institutional Trading & Portfolio Analytics Dashboard.

Keeping every tunable constant here (rather than scattered through the app)
means swapping the watchlist, benchmark, or data provider later is a one-file
change -- important when the data layer is deliberately built to be provider-
agnostic (see src/data/market_data.py).
"""

# ---------------------------------------------------------------------------
# Watchlist / universe
# ---------------------------------------------------------------------------
# Named watchlist defaults now live in src/data/watchlists.py
# (DEFAULT_WATCHLISTS) since Phase 4 -- this used to hold a single flat
# list here, superseded by that module's multi-watchlist persistence.

# Benchmark used for performance comparison (Phase 2) and beta calc (Phase 3).
# ^GSPC = S&P 500. Swap to "^NSEI" (Nifty 50) if you want an India-desk framing.
BENCHMARK_TICKER = "^GSPC"
BENCHMARK_LABEL = "S&P 500"

# ---------------------------------------------------------------------------
# Sample portfolio
# ---------------------------------------------------------------------------
# No brokerage is connected -- this is a synthetic book so the dashboard has
# something realistic to render. It deliberately spans four asset classes
# (not just equities) so the "allocation by sector AND asset class" views
# in the brief are both meaningful rather than degenerate.
SAMPLE_PORTFOLIO_PATH = "data/sample_portfolio.csv"

# yfinance's sector/industry classification is reliable for single stocks but
# returns nothing useful (or nothing at all) for ETFs and is meaningless for
# cash. These overrides win before any live lookup is attempted.
SECTOR_OVERRIDES = {
    "AGG": "Fixed Income",
    "GLD": "Commodities",
    "CASH": "Cash",
}
ASSET_CLASS_OVERRIDES = {
    "AGG": "Fixed Income",
    "GLD": "Commodities",
    "CASH": "Cash",
}
# Tickers that should never hit the live quote endpoint (no market to quote).
NO_QUOTE_TICKERS = {"CASH"}

# ---------------------------------------------------------------------------
# Data refresh / caching
# ---------------------------------------------------------------------------
# yfinance quotes are already 15-20 min delayed intraday (Yahoo's free tier),
# and hammering it faster than this just risks a 429 rate-limit for no benefit.
QUOTE_CACHE_TTL_SECONDS = 60
HISTORY_CACHE_TTL_SECONDS = 900  # 15 min -- daily bars don't need to be fresher
SECTOR_CACHE_TTL_SECONDS = 3600  # sector classification changes essentially never
NEWS_CACHE_TTL_SECONDS = 600

# ---------------------------------------------------------------------------
# Theme (mirrors .streamlit/config.toml -- kept here too so Plotly figures
# and custom CSS can reference the exact same palette instead of drifting)
# ---------------------------------------------------------------------------
COLOR_BG = "#0A0E14"
COLOR_BG_SECONDARY = "#131822"
COLOR_BORDER = "#232A38"
COLOR_TEXT = "#E4E7EB"
COLOR_TEXT_MUTED = "#7C8798"
COLOR_ACCENT = "#E8A33D"       # amber -- deliberate nod to terminal lineage (Bloomberg-esque),
                                # not decoration: it's also colourblind-safer than red/green alone
COLOR_GAIN = "#3FB950"
COLOR_LOSS = "#F85149"

PLOTLY_TEMPLATE = "plotly_dark"
FONT_FAMILY = "'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace"
