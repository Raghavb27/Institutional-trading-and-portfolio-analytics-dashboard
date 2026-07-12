"""
Regression-test fixture for the watchlist sidebar's interactive state
management -- deliberately excludes yfinance entirely (unlike the real
app.py), for two reasons: (1) the underlying logic is provider-independent,
and (2) in at least one sandboxed CI-like environment encountered during
development, running the FULL app.py through AppTest.run() a second time
in the same process reproducibly segfaulted, specifically when yfinance
calls were involved (isolated via direct comparison: raw repeated yfinance
calls, even at matching volume, never crashed outside Streamlit -- see
README) -- this fixture sidesteps that risk entirely while still testing
the exact interactive state-management pattern app.py uses.

Mirrors app.py's sidebar watchlist logic. If that logic changes in app.py,
update this fixture to match, or this test stops meaning what it claims to.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from src.data import watchlists as watchlists_module

_WATCHLISTS_PATH = os.environ.get("TEST_WATCHLISTS_PATH", watchlists_module.DEFAULT_PATH)

if "watchlists" not in st.session_state:
    st.session_state["watchlists"] = watchlists_module.load_watchlists(_WATCHLISTS_PATH)
if "_active_watchlist" not in st.session_state:
    st.session_state["_active_watchlist"] = next(iter(st.session_state["watchlists"]))

# One-shot override, applied BEFORE the widget renders (legal -- the widget
# hasn't been instantiated yet in THIS run). A handler later in the script
# (create/delete) can't set st.session_state["_active_watchlist"] directly
# once that widget has already rendered earlier in the same run -- Streamlit
# forbids modifying a widget's own key after its own instantiation in that
# run. Queuing the desired value here and consuming it next run (via
# st.rerun()) is the correct pattern instead.
if "_pending_active_override" in st.session_state:
    override = st.session_state.pop("_pending_active_override")
    if override in st.session_state["watchlists"]:
        st.session_state["_active_watchlist"] = override

watchlist_names = list(st.session_state["watchlists"].keys())
active_name = st.selectbox("Active watchlist", options=watchlist_names, key="_active_watchlist")

saved_tickers = st.session_state["watchlists"][active_name]
watchlist_input = st.text_area(
    "Tickers", value=", ".join(saved_tickers), key=f"tickers_input__{active_name}"
)
watchlist = watchlists_module.normalize_tickers(watchlist_input.split(","))

if watchlist != saved_tickers and watchlist:
    if st.button(f"Save to '{active_name}'"):
        st.session_state["watchlists"] = watchlists_module.update_watchlist(
            st.session_state["watchlists"], active_name, watchlist
        )
        watchlists_module.save_watchlists(st.session_state["watchlists"], _WATCHLISTS_PATH)
        st.rerun()

with st.expander("New watchlist"):
    new_name = st.text_input("Name", key="new_watchlist_name_input")
    new_tickers_raw = st.text_input("Tickers", key="new_watchlist_tickers_input")
    if st.button("Create", key="create_watchlist_btn"):
        try:
            new_watchlists = watchlists_module.create_watchlist(
                st.session_state["watchlists"], new_name, new_tickers_raw.split(",")
            )
            st.session_state["watchlists"] = new_watchlists
            watchlists_module.save_watchlists(new_watchlists, _WATCHLISTS_PATH)
            st.session_state["_pending_active_override"] = new_name.strip()
            st.rerun()
        except ValueError as e:
            st.error(str(e))

if len(st.session_state["watchlists"]) > 1:
    if st.button("Delete this watchlist"):
        remaining = watchlists_module.delete_watchlist(st.session_state["watchlists"], active_name)
        st.session_state["watchlists"] = remaining
        watchlists_module.save_watchlists(remaining, _WATCHLISTS_PATH)
        st.session_state["_pending_active_override"] = next(iter(remaining))
        st.rerun()
