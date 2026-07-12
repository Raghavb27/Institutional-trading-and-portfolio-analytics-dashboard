# Institutional Trading & Portfolio Analytics Dashboard

A simulated sell-side trading desk terminal: live-ish market watchlist (with
named, persisted multi-watchlist support), portfolio holdings with realized
and unrealized P&L, sector & asset-class allocation, performance analytics
(returns, benchmark comparison, Sharpe), risk analytics (volatility, beta,
correlation, drawdown, VaR), and a de-duplicated, recency-sorted news feed
-- built with Streamlit, yfinance, pandas, and Plotly.

**Why this project:** most "stock dashboard" portfolio pieces stop at price
charts. This one is scoped around what a Global Markets sales & trading desk
actually monitors -- position-level P&L, allocation, benchmark-relative
performance, and risk exposure -- with the data layer deliberately isolated
so it's a realistic step from "free demo feed" to "connected to a real
execution/market-data API."

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Market watchlist, portfolio holdings + P&L, sector/asset-class allocation | ✅ Built |
| 2 | Daily/cumulative returns, benchmark comparison, Sharpe ratio, realized P&L (FIFO) | ✅ Built |
| 3 | Rolling volatility, beta, correlation matrix, drawdown, VaR | ✅ Built |
| 4 | Multi-watchlist support, richer news curation | ✅ Built |
| 4 | Deployment | 📄 Documented below -- not something this dev environment can perform itself (no cloud account access) |
| 4 | Screenshots / demo GIF | ⏳ Needs a real local run -- add after `streamlit run app.py` |

## Screenshots

*(Add after running locally -- `streamlit run app.py`, then screenshot each tab.)*

## Features

**Phase 1 -- Market & Portfolio Core**
- **Market Watchlist** -- live-ish quote table (colour-coded change/% change), candlestick history chart per ticker
- **Portfolio** -- synthetic sample book across Equity, Fixed Income, Commodities, and Cash; position-level unrealized P&L; sector allocation donut; asset-class allocation donut; per-position P&L bar chart

**Phase 2 -- Performance**
- Reconstructed portfolio NAV history from today's holdings x historical prices (see caveat below)
- Cumulative return overlay chart: portfolio vs. `^GSPC` benchmark
- Headline metrics: portfolio & benchmark return over the selected window, Sharpe ratio, annualized alpha, annualized tracking error
- Configurable lookback window (3mo / 6mo / 1y)
- **Realized P&L via FIFO lot matching** against an actual transaction log (`data/transactions.csv`) -- total and per-ticker, handles multi-lot sells, gains and losses

**Phase 3 -- Risk**
- Headline metrics: beta vs. benchmark, max drawdown, 95% 1-day historical VaR, realized annualized volatility
- Drawdown (underwater) chart
- Toggleable rolling metric chart -- volatility or returns, window selectable (21/63/252 trading days)
- Correlation matrix heatmap across portfolio holdings

**Phase 4 -- Watchlists & News**
- Multiple named, persisted watchlists (create / edit / delete from the sidebar) -- backed by `data/watchlists.json`, survives a browser refresh on local runs
- Unified news feed across the active watchlist: de-duplicated (a story mentioned under several tickers shows once, tagged with all of them), sorted by recency, with human-readable relative timestamps ("2h ago")

## Tech stack

Python · Streamlit · yfinance · pandas · NumPy · Plotly

## Architecture

```
Data Sources (Yahoo Finance via yfinance; swappable)
        |
Data Layer      src/data/market_data.py   -- quotes, history, sector, news (cached)
                src/data/portfolio.py     -- holdings, P&L, allocation (pure, unit-testable)
                src/data/watchlists.py    -- named watchlist CRUD + JSON persistence
                src/data/transactions.py  -- transaction log loading + validation
        |
Analytics Layer src/analytics/performance.py  -- Phase 2, built (returns, Sharpe, FIFO realized P&L)
                src/analytics/risk.py         -- Phase 3, built
        |
Visualization   src/visuals/charts.py    -- all Plotly figure construction
        |
UI              app.py                   -- Streamlit layout, 5 tabs
```

The data layer is the one deliberate seam: every yfinance call lives in
`market_data.py` and nowhere else. Swapping in Alpaca (for real paper-trading
positions and tighter latency) or Polygon (for exchange-quality data) later
means rewriting that one file's function bodies -- the rest of the app
(portfolio math, analytics, charts, UI) doesn't know or care where quotes
come from.

## Data source & a limitation worth knowing for the interview

Quotes come from Yahoo Finance via `yfinance`, which is free but **not**
real-time: intraday prices are delayed roughly 15-20 minutes, and the
library is an unofficial wrapper around Yahoo's internal endpoints, so it
can rate-limit (`YFRateLimitError`) or occasionally break when Yahoo changes
their site. The app handles both cases -- failed/rate-limited quotes fall
back to cost basis and surface a warning banner rather than crashing the
page (see `tests/test_logic.py` and the `AppTest`-based check for how this
was verified: the sandbox this was built in can't reach Yahoo's endpoints
at all, so "total quote failure" was the actual tested path, not a
theoretical one).

Worth being upfront about this rather than implying a live execution feed --
knowing the difference between demo-grade and production-grade market data
infrastructure is itself a signal worth being able to speak to.

## A second thing worth knowing: reconstructed NAV isn't realized performance

The Performance tab's unrealized-return series comes from
`portfolio_nav_history()`, which multiplies *today's* share counts by each
ticker's *historical* Close price -- i.e. "what would this exact book have
been worth on past dates," not "what I actually made since I bought each
position." Those are the same thing only if the book never changed.

**Realized P&L is different and doesn't have this caveat** -- it's computed
via FIFO lot matching against an actual transaction log
(`data/transactions.csv`: date, ticker, side, shares, price), so it reflects
real trade history, not a reconstruction. That log was deliberately
constructed to reconcile exactly with `data/sample_portfolio.csv`'s current
shares and average cost -- `tests/test_logic.py` has a test that verifies
this cross-file consistency programmatically rather than just asserting it,
since two independent data files describing the same book is exactly the
kind of thing that silently drifts apart if nothing checks it.

## A third thing worth knowing: `float == 0` is not how you check "no variance"

`portfolio_beta()` originally guarded against division-by-zero with
`market_returns.var() == 0`. That guard never actually fired: the
floating-point variance of a genuinely constant series (e.g. `[0.01]*10`)
computes to something like `3.3e-36`, not exactly `0.0`, because squaring
and summing floating-point deviations leaves rounding noise even when
every input value is bit-identical. The exact-equality check silently let
a near-zero denominator through, which produces a wildly unstable beta
instead of a clean "undefined" result. Fixed with a `1e-12` threshold
(comfortably below any real return-data variance and comfortably above
the float-noise floor) instead of exact equality -- caught by testing a
deliberately constant-input case, not by inspection; it's the kind of bug
that hides fine until the one input that triggers it. `tests/test_logic.py`
has a regression test for this specific case.

## A fourth thing worth knowing: watchlist persistence won't survive most free cloud hosts

Named watchlists save to `data/watchlists.json` on disk -- reliable for
local runs, but most free hosting (Streamlit Community Cloud included) has
an **ephemeral filesystem**: it resets on every redeploy, and a multi-instance
deployment wouldn't even share one local file across instances. This is
fine for a demo shown from a single running instance, but it's not real
persistence. A production version would swap this for a small database or
per-user cloud storage -- deliberately out of scope here, but worth being
able to name if asked "does this scale."

## A fifth thing worth knowing: `index=` on a Streamlit widget only applies once

The watchlist selectbox originally used `st.selectbox(..., index=watchlist_names.index(active_name))`,
re-deriving `index` from a tracked variable every run. That only works the
*first* time a widget renders -- after that, Streamlit's widgets keep their
own key-tracked state, and a changing `index` argument on later reruns is
silently ignored. Practically: after creating a new watchlist and setting
the "should be active" variable correctly, `st.session_state` was right but
the selectbox kept visually showing the old selection. Session state was
correct; the screen lied.

The first fix attempt made it worse: syncing the widget's key to the
tracked variable at the top of every run *did* make programmatic switches
work, but it couldn't tell "the user just changed this" apart from "the
app wants to override this" -- both look identical (widget value differs
from the tracked variable), so it silently clobbered manual selections.

The working fix is a one-shot pending-override flag: a handler that needs
to force a switch (create/delete) sets `_pending_active_override` instead
of the widget's own key directly (which Streamlit forbids once that widget
has already rendered earlier in the same script pass -- `StreamlitAPIException`,
hit directly during development, not assumed), and the top of the script
consumes and clears that flag *before* the widget renders on the next run.
`tests/fixtures/watchlist_sidebar_fixture.py` plus
`tests/test_logic.py::test_watchlist_sidebar_full_interaction_sequence`
exercise the actual click-through sequence via `AppTest` and would fail
under either of the two earlier (buggy) versions -- this is exactly the
class of bug that a single-render smoke test cannot catch, since it only
shows up across multiple interactions.

## A sixth thing: an environment-specific instability, found and isolated, not fixed

Running the *full* `app.py` (with its yfinance calls) through `AppTest.run()`
twice in the same process reproducibly segfaulted in the sandbox this was
built in. Isolating it: raw repeated yfinance calls, even at volume matching
real app usage (~64 calls across 8 tickers x quotes/history/sector/news,
twice), never crashed outside Streamlit. A minimal fixture with the
identical interactive logic but zero yfinance calls survived a full
multi-step interaction sequence without issue. That points at something in
how `AppTest`'s bare-mode script execution interacts with yfinance's
underlying HTTP client (`curl_cffi`) specifically under this sandbox's
total-network-failure condition (every single call blocked at the proxy
layer) -- not a bug in this project's code, and not reproduced in
`get_quotes()`/`get_curated_news()`'s own error handling, both of which
degrade correctly. It's also very unlikely to reflect real usage: a real
deployment has a working network connection to Yahoo, so the 100%-every-
call-fails condition that seems to trigger it is a sandbox artifact, not a
realistic failure mode. Documented rather than "fixed" because there's
nothing in this codebase to fix -- the interactive UI regression test above
sidesteps it entirely by testing the identical logic without yfinance in
the loop, which is what actually let the real bug (the selectbox one) get
caught and fixed despite this constraint.

## Deployment

This has been prepared for Streamlit Community Cloud but not actually
deployed from this environment (no cloud account access here). Steps,
verified against Streamlit's current docs rather than assumed from memory
(deployment mechanics change -- `runtime.txt` for pinning Python version,
for instance, is **not** current; Python version is now chosen from a
dropdown at deploy time instead):

1. Push this repo to GitHub (public, or private if you connect your account).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click "New app."
3. Point it at this repo, branch `main` (or whichever you push to), main file path `app.py`.
4. In "Advanced settings," set the Python version to **3.12** -- matches what this was built and tested against. A mismatch here is a real, common failure mode: a Python 3.13-vs-3.12 mismatch is exactly what broke someone's pandas wheel build in a recent (Jan 2026) Streamlit forum thread, and can't be changed after deploying without deleting and redeploying the app.
5. `requirements.txt` is auto-detected from the repo root -- nothing else to configure. No `packages.txt` needed (no non-Python system dependencies).
6. Nothing currently needs secrets (yfinance is free/keyless) -- `.streamlit/secrets.toml.example` shows the pattern for when that changes.
7. Deploy. Expect the free tier's usual constraints: the app sleeps after inactivity, and cold starts take a few seconds.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Testing

- `tests/test_logic.py` -- 72 tests against synthetic data: position P&L,
  cash handling, sector/asset-class allocation weights, missing-quote
  fallback (Phase 1); daily/cumulative return, Sharpe ratio, benchmark
  alignment across mismatched date ranges, tracking error, alpha, NAV
  reconstruction including partial-data and total-failure cases, and FIFO
  realized P&L -- gains, losses, multi-lot sells, oversell rejection, and
  the cross-file reconciliation against `sample_portfolio.csv` (Phase 2);
  rolling volatility/returns, beta (including an exact-construction case
  and a regression test for a real epsilon-comparison bug caught during
  development), correlation matrix, drawdown, and VaR (Phase 3); watchlist
  CRUD and file-based persistence (including corrupt-file recovery, via
  `tmp_path` so tests never touch the real data file) and news dedup/sort/
  relative-time logic via an injected fake fetcher (Phase 4)
- `tests/fixtures/watchlist_sidebar_fixture.py` +
  `test_watchlist_sidebar_full_interaction_sequence` -- exercises the
  actual widget click-through sequence (create, manual switch, edit+save,
  delete, no-op-rerun stability, empty-name validation, last-watchlist
  protection) via `AppTest`, not just the underlying functions. This is
  what caught the `index=`/widget-state bug documented above -- a
  single-render smoke test structurally cannot catch a bug that only
  shows up across multiple interactions.
- Streamlit's `AppTest` framework was also used throughout development to
  execute the full `app.py` headlessly (single-run only -- see the sixth
  "worth knowing" section above) and confirm it degrades gracefully under
  total data-fetch failure, rather than relying on a manual click-through

Run the logic tests with:
```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

## Roadmap detail

**Phase 2 -- Performance.** ✅ Done, including realized P&L. FIFO lot
matching in `src/analytics/performance.py` against `data/transactions.csv`
-- handles gains, losses, multi-lot sells, and rejects an oversell (a
long-only model, so selling more than is held means the data is
inconsistent, not something to silently allow).

**Phase 3 -- Risk.** ✅ Done. Rolling volatility, rolling returns, portfolio
beta vs. benchmark, correlation matrix across holdings, max drawdown,
historical VaR -- all in `src/analytics/risk.py`, wired into the Risk tab.

**Phase 4 -- Watchlists & News.** ✅ Done. Multi-watchlist CRUD + JSON
persistence in `src/data/watchlists.py`; de-duplicated, recency-sorted news
in `market_data.get_curated_news()`. Deployment is documented above but not
performed (no cloud account access from this environment); screenshots need
a real local run to be honest rather than staged.

## What's left, precisely

Every analytics feature in the original four-phase brief is built and
tested -- including realized P&L, which was the one deliberate gap through
most of this build. What's left is exactly two things, both outside what
this environment can do rather than unfinished code: an actual deployed
instance (vs. deployment-ready + documented), and real screenshots (vs. the
synthetic-data preview shared in chat during development).
