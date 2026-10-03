"""
app/tools/market.py
-------------------
Market data tools used by the /market/today endpoint and the daily scheduler.

Design
------
- `build_today()` is a plain function with no FastAPI dependencies.
  Both the HTTP route and the APScheduler job call it.
- Data comes from yfinance (delayed EOD prices, typically 15-min lag).
  This is clearly labelled in the API response.
- A 20-ticker watchlist is hardcoded here; edit WATCHLIST to customise it.
  (Keeping it small limits yfinance request volume on free tier.)
- The snapshot path is read from the DATA_DIR env var (defaults to data/).

Fallback contract
-----------------
GET /market/today:
  1. Try a live fetch via build_today().
  2. If the fetch raises or returns all errors, read SNAPSHOT_PATH.
  3. If the snapshot exists, return it with {"stale": true, "snapshot_time": "..."}.
  4. If neither works, return {"stocks": [], "errors": [...], "stale": false}.
  Never crash — always return a valid JSON response.

Python 3.14 notes
-----------------
yfinance >= 0.2.40 installs fine on CPython 3.14 as of 2024-12.
apscheduler 3.x uses pkg_resources (setuptools) which works on 3.14 but
emits a DeprecationWarning; we suppress it at scheduler startup.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# ── Watchlist ──────────────────────────────────────────────────────────────────
# US blue-chips + a few Indian tickers (yfinance uses .NS for NSE).
# Keep to ≤20 to stay well within yfinance rate limits.
WATCHLIST: list[str] = [
    # US
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "JPM", "V", "UNH",
    # India (NSE)
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BAJFINANCE.NS", "TITAN.NS",
]

# ── Paths ──────────────────────────────────────────────────────────────────────
_DATA_DIR     = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent.parent / "data"))
SNAPSHOT_PATH = _DATA_DIR / "market_snapshot.json"


# ── Core fetch function ────────────────────────────────────────────────────────

def build_today() -> dict:
    """
    Fetch the latest closing price and basic stats for every ticker in WATCHLIST.

    Returns a dict:
    {
        "generated_at": "<ISO-8601 UTC>",
        "label": "Delayed prices — typically 15-min lag (yfinance)",
        "stocks": [
            {
                "ticker": "AAPL",
                "name":   "Apple Inc.",
                "price":  189.30,
                "change_pct": 1.42,     # % change from previous close
                "market_cap": 2.9e12,   # USD, may be None
                "volume":  54_000_000,  # shares, may be None
                "currency": "USD",
            },
            ...
        ],
        "errors": ["RELIANCE.NS: no data returned"],   # tickers that failed
        "stale":  false,
    }

    Raises an exception only if yfinance itself cannot be imported or the
    call raises at the module level.  Per-ticker failures are collected in
    the "errors" list so a single bad ticker doesn't abort the whole response.
    """
    import yfinance as yf   # imported here so tests can mock it easily

    stocks: list[dict] = []
    errors: list[str]  = []

    for ticker in WATCHLIST:
        try:
            info = yf.Ticker(ticker).fast_info
            # fast_info is a lightweight dict-like object that avoids heavy
            # API calls; not all fields are always populated for non-US tickers.
            price        = getattr(info, "last_price",       None)
            prev_close   = getattr(info, "previous_close",   None)
            market_cap   = getattr(info, "market_cap",       None)
            volume       = getattr(info, "three_month_average_volume", None)
            currency     = getattr(info, "currency",         "USD")
            name         = getattr(info, "quote_type",       ticker)  # fallback to ticker

            if price is None:
                errors.append(f"{ticker}: no price data returned")
                continue

            change_pct: float | None = None
            if prev_close and prev_close != 0:
                change_pct = round((price - prev_close) / prev_close * 100, 2)

            stocks.append({
                "ticker":     ticker,
                "name":       name,
                "price":      round(float(price), 4),
                "change_pct": change_pct,
                "market_cap": int(market_cap) if market_cap else None,
                "volume":     int(volume)     if volume     else None,
                "currency":   currency or "USD",
            })

        except Exception as exc:
            log.warning("market.build_today: %s failed — %s", ticker, exc)
            errors.append(f"{ticker}: {exc}")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label":        "Delayed prices — typically 15-min lag (yfinance)",
        "stocks":       stocks,
        "errors":       errors,
        "stale":        False,
    }


# ── Snapshot helpers ───────────────────────────────────────────────────────────

def save_snapshot(data: dict) -> None:
    """Write data to SNAPSHOT_PATH as JSON (called by the scheduler)."""
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("Market snapshot saved to %s", SNAPSHOT_PATH)


def load_snapshot() -> dict | None:
    """
    Read the last saved snapshot.
    Returns None if the file does not exist or cannot be parsed.
    """
    if not SNAPSHOT_PATH.exists():
        return None
    try:
        return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Failed to read snapshot: %s", exc)
        return None


# ── Route helper (called by api.py) ───────────────────────────────────────────

def get_market_today() -> dict:
    """
    Try a live fetch; fall back to the snapshot if that fails.
    Always returns a valid dict — never raises.
    """
    try:
        data = build_today()
        # If every single ticker failed, treat it as a fetch failure and fall back.
        if data["stocks"] or not data["errors"]:
            return data
        # All tickers errored — fall through to snapshot
        raise ValueError("All tickers returned errors")
    except Exception as live_exc:
        log.warning("Live fetch failed (%s); trying snapshot", live_exc)
        snapshot = load_snapshot()
        if snapshot:
            snapshot = dict(snapshot)        # copy so we don't mutate the cached version
            snapshot["stale"]         = True
            snapshot["snapshot_time"] = snapshot.get("generated_at")
            snapshot["live_error"]    = str(live_exc)
            return snapshot
        # Snapshot also unavailable — return an honest empty response
        return {
            "generated_at": None,
            "label":        "Delayed prices — typically 15-min lag (yfinance)",
            "stocks":       [],
            "errors":       [f"Live fetch failed: {live_exc}", "No snapshot available."],
            "stale":        False,
        }
