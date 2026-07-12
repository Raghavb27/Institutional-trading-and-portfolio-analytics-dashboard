"""
Named, persisted watchlists -- Phase 4.

Backed by a JSON file rather than pure st.session_state so choices survive
a browser refresh during local use. Known limitation, documented rather
than hidden: most free cloud hosts (Streamlit Community Cloud included)
have an ephemeral filesystem, so this file-based persistence works
reliably for local runs but won't reliably survive a redeploy/restart in
the cloud -- see README. A real deployment would swap this for a small
database or a per-user cloud storage bucket; out of scope for a demo.

CRUD functions are pure (dict in, new dict out, never mutate the input) so
they're testable without touching the filesystem at all -- only
load_watchlists/save_watchlists do I/O.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PATH = "data/watchlists.json"

DEFAULT_WATCHLISTS = {
    "Diversified": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM", "XOM", "JNJ"],
    "Tech": ["AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMZN"],
}


def load_watchlists(path: str = DEFAULT_PATH) -> dict[str, list[str]]:
    """
    Load named watchlists from a JSON file. Seeds the file with
    DEFAULT_WATCHLISTS on first run (file doesn't exist yet), and falls
    back to the same defaults (without touching the file) if it exists
    but is corrupt/unreadable -- a demo shouldn't hard-crash on a bad
    local file, it should recover to something usable.
    """
    file_path = Path(path)
    if not file_path.exists():
        save_watchlists(DEFAULT_WATCHLISTS, path)
        return dict(DEFAULT_WATCHLISTS)
    try:
        with file_path.open() as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data:
            return dict(DEFAULT_WATCHLISTS)
        return data
    except (json.JSONDecodeError, OSError):
        return dict(DEFAULT_WATCHLISTS)


def save_watchlists(watchlists: dict[str, list[str]], path: str = DEFAULT_PATH) -> None:
    """Write the full watchlists dict to disk, creating parent dirs if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w") as f:
        json.dump(watchlists, f, indent=2)


def normalize_tickers(raw: list[str]) -> list[str]:
    """Strip/uppercase/de-duplicate a raw ticker list, preserving order of
    first appearance -- shared by every entry point that accepts user-typed
    tickers (sidebar text input, new-watchlist form)."""
    seen = set()
    result = []
    for t in raw:
        cleaned = t.strip().upper()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def create_watchlist(watchlists: dict[str, list[str]], name: str, tickers: list[str]) -> dict[str, list[str]]:
    """Returns a NEW dict with the watchlist added. Raises ValueError on
    an empty/duplicate name or an empty ticker list, rather than silently
    creating something unusable."""
    name = name.strip()
    if not name:
        raise ValueError("Watchlist name cannot be empty.")
    if name in watchlists:
        raise ValueError(f"A watchlist named '{name}' already exists.")
    normalized = normalize_tickers(tickers)
    if not normalized:
        raise ValueError("Watchlist needs at least one ticker.")
    updated = dict(watchlists)
    updated[name] = normalized
    return updated


def update_watchlist(watchlists: dict[str, list[str]], name: str, tickers: list[str]) -> dict[str, list[str]]:
    """Returns a NEW dict with an existing watchlist's tickers replaced.
    Raises ValueError if the name doesn't exist -- use create_watchlist
    for a new one, so a typo doesn't silently spawn an unintended entry."""
    if name not in watchlists:
        raise ValueError(f"Watchlist '{name}' does not exist.")
    updated = dict(watchlists)
    updated[name] = normalize_tickers(tickers)
    return updated


def delete_watchlist(watchlists: dict[str, list[str]], name: str) -> dict[str, list[str]]:
    """Returns a NEW dict with the watchlist removed. No-op (not an error)
    if the name doesn't exist, since "delete" being idempotent is more
    useful than raising on a double-click."""
    updated = dict(watchlists)
    updated.pop(name, None)
    return updated
