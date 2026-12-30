"""
app/tools/nse_bse.py
--------------------
India-specific market utilities.

Provides:
- INDIA_TICKERS   — curated dict of 20 NSE tickers with company name + sector
- fetch_nifty50_history(days) — price history for the Nifty 50 index (^NSEI)

Design notes
- Uses yfinance; ^NSEI is the Nifty 50 index symbol.
- Returns the same row format as fetch_price_history() so callers can
  reuse the same processing logic.
- Never raises — returns ([], error_string) on failure.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Any, Optional

import yfinance as yf

log = logging.getLogger(__name__)

NIFTY50_SYMBOL = "^NSEI"


# ── Curated Indian ticker universe ────────────────────────────────────────────
# 20 NSE large-cap and mid-cap tickers across 10 sectors.
# Used by the backtest evaluator and the autocomplete widget.

INDIA_TICKERS: dict[str, dict[str, str]] = {
    # Technology (IT Services)
    "TCS.NS":           {"name": "Tata Consultancy Services",    "sector": "Technology"},
    "INFY.NS":          {"name": "Infosys",                      "sector": "Technology"},
    "WIPRO.NS":         {"name": "Wipro",                        "sector": "Technology"},
    # Financials (Banks / NBFC)
    "HDFCBANK.NS":      {"name": "HDFC Bank",                    "sector": "Financials"},
    "ICICIBANK.NS":     {"name": "ICICI Bank",                   "sector": "Financials"},
    "SBIN.NS":          {"name": "State Bank of India",          "sector": "Financials"},
    "BAJFINANCE.NS":    {"name": "Bajaj Finance",                "sector": "Financials"},
    # Energy / Conglomerate
    "RELIANCE.NS":      {"name": "Reliance Industries",          "sector": "Energy / Conglomerate"},
    "NTPC.NS":          {"name": "NTPC",                         "sector": "Energy / Power"},
    # Consumer Staples / FMCG
    "HINDUNILVR.NS":    {"name": "Hindustan Unilever",           "sector": "Consumer Staples"},
    "ITC.NS":           {"name": "ITC",                          "sector": "Consumer Staples"},
    # Industrials / Infrastructure
    "LT.NS":            {"name": "Larsen & Toubro",              "sector": "Industrials"},
    "ADANIPORTS.NS":    {"name": "Adani Ports & SEZ",            "sector": "Industrials"},
    # Pharmaceuticals / Healthcare
    "SUNPHARMA.NS":     {"name": "Sun Pharmaceutical",           "sector": "Pharma"},
    "DRREDDY.NS":       {"name": "Dr. Reddy's Laboratories",     "sector": "Pharma"},
    # Automobiles
    "MARUTI.NS":        {"name": "Maruti Suzuki India",          "sector": "Automobiles"},
    "TATAMOTORS.NS":    {"name": "Tata Motors",                  "sector": "Automobiles"},
    # Metals / Mining
    "TATASTEEL.NS":     {"name": "Tata Steel",                   "sector": "Metals"},
    # Telecommunications
    "BHARTIARTL.NS":    {"name": "Bharti Airtel",                "sector": "Telecom"},
    # Cement / Materials
    "ULTRACEMCO.NS":    {"name": "UltraTech Cement",             "sector": "Materials"},
}

# Short names for autocomplete (strip .NS suffix)
INDIA_TICKER_NAMES: dict[str, str] = {
    sym.replace(".NS", ""): meta["name"]
    for sym, meta in INDIA_TICKERS.items()
}


# ── Nifty 50 price history ─────────────────────────────────────────────────────

def fetch_nifty50_history(
    days: int = 365,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    Fetch Nifty 50 price history via yfinance (symbol: ^NSEI).

    Returns (rows, error_message).
    rows format: same as fetch_price_history() —
        {"date": date, "open": float, "high": float,
         "low": float, "close": float, "volume": int}
    error_message is None on success.
    """
    end   = date.today()
    start = end - timedelta(days=days)
    t0    = time.perf_counter()

    try:
        tk   = yf.Ticker(NIFTY50_SYMBOL)
        hist = tk.history(start=str(start), end=str(end), auto_adjust=True)
        if hist.empty:
            return [], f"yfinance returned empty history for Nifty 50 ({NIFTY50_SYMBOL})"
        rows = [
            {
                "date":   idx.date(),
                "open":   float(row["Open"]),
                "high":   float(row["High"]),
                "low":    float(row["Low"]),
                "close":  float(row["Close"]),
                "volume": int(row["Volume"]),
            }
            for idx, row in hist.iterrows()
        ]
        elapsed = time.perf_counter() - t0
        log.debug("fetch_nifty50_history(%d days): %.1fs, %d rows", days, elapsed, len(rows))
        return rows, None
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log.warning("fetch_nifty50_history failed (%.1fs): %s", elapsed, exc)
        return [], f"Could not fetch Nifty 50 history: {exc}"
