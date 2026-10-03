"""
app/tools/market_data.py
------------------------
Fetches price history and key fundamentals from yfinance.

Design notes:
- Returns raw dicts; the Researcher agent converts these into Evidence items.
- Never raises on missing data — returns None for unavailable fields so the
  caller can log them in fetch_errors and degrade gracefully.
- Supports US tickers (AAPL), Indian NSE (.NS) and BSE (.BO) tickers.
  EDGAR filings are NOT attempted for .NS / .BO tickers (handled in edgar.py).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any, Optional

import yfinance as yf

log = logging.getLogger(__name__)

# Fundamentals we want to surface; maps our label → yfinance info key
FUNDAMENTAL_KEYS: dict[str, str] = {
    "Market Cap": "marketCap",
    "Trailing P/E": "trailingPE",
    "Forward P/E": "forwardPE",
    "Price/Book": "priceToBook",
    "Revenue (TTM)": "totalRevenue",
    "Gross Margin": "grossMargins",
    "Operating Margin": "operatingMargins",
    "Net Margin": "profitMargins",
    "EPS (TTM)": "trailingEps",
    "Revenue Growth (YoY)": "revenueGrowth",
    "Earnings Growth (YoY)": "earningsGrowth",
    "Debt/Equity": "debtToEquity",
    "Current Ratio": "currentRatio",
    "Free Cash Flow": "freeCashflow",
    "Dividend Yield": "dividendYield",
    "52-Week High": "fiftyTwoWeekHigh",
    "52-Week Low": "fiftyTwoWeekLow",
    "Beta": "beta",
    "Sector": "sector",
    "Industry": "industry",
    "Country": "country",
    "Currency": "currency",
    "Long Business Summary": "longBusinessSummary",
}

# How many calendar days of price history to fetch
PRICE_HISTORY_DAYS = 365


def fetch_price_history(
    ticker: str,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    Returns (rows, error_message).

    Each row: {"date": date, "open": float, "high": float,
               "low": float, "close": float, "volume": int}
    error_message is None on success; a description string on failure.
    """
    end = date.today()
    start = end - timedelta(days=PRICE_HISTORY_DAYS)
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(start=str(start), end=str(end), auto_adjust=True)
        if hist.empty:
            return [], f"yfinance returned empty price history for {ticker}"
        rows = [
            {
                "date": idx.date(),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(row["Volume"]),
            }
            for idx, row in hist.iterrows()
        ]
        return rows, None
    except Exception as exc:  # network error, bad ticker, etc.
        log.warning("fetch_price_history(%s) failed: %s", ticker, exc)
        return [], str(exc)


def fetch_fundamentals(
    ticker: str,
) -> tuple[dict[str, Any], list[str]]:
    """
    Returns (fundamentals_dict, errors).

    fundamentals_dict maps our label → value (could be None if unavailable).
    errors is a list of descriptions for values that could not be fetched.
    """
    try:
        info = yf.Ticker(ticker).info
    except Exception as exc:
        log.warning("fetch_fundamentals(%s) failed: %s", ticker, exc)
        return {}, [f"yfinance .info fetch failed for {ticker}: {exc}"]

    result: dict[str, Any] = {}
    errors: list[str] = []

    for label, key in FUNDAMENTAL_KEYS.items():
        val = info.get(key)
        if val is None or val == "None":
            errors.append(f"fundamental '{label}' not available for {ticker}")
        else:
            result[label] = val

    return result, errors


def get_currency(ticker: str) -> str:
    """Best-effort: return the currency string or 'USD' as fallback."""
    try:
        info = yf.Ticker(ticker).info
        return info.get("currency") or "USD"
    except Exception:
        return "USD"
