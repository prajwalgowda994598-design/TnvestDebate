"""
app/tools/market_data.py
------------------------
Fetches price history and key fundamentals from yfinance.

Design notes:
- Returns raw dicts; the Researcher agent converts these into Evidence items.
- Never raises on missing data — returns None for unavailable fields so the
  caller can log them in fetch_errors and degrade gracefully.
- Indian NSE (.NS) and BSE (.BO) tickers only.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date, timedelta
from typing import Any, Optional

import yfinance as yf

from app.tools import smartapi_client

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


VALID_SUFFIXES = (".NS", ".BO")
_INDIAN_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9&-]{0,29}$")


def validate_indian_ticker(raw: str) -> str:
    """
    Validate and normalise an Indian NSE/BSE stock ticker.

    Rules:
    - Uppercase and strip whitespace
    - Accept <SYMBOL>, <SYMBOL>.NS, or <SYMBOL>.BO (any valid NSE/BSE ticker)
    - Auto-append ".NS" if there is no suffix
    - Reject anything else (empty, index '^...', unsupported suffix like .US/.L/.NE,
      multiple dots, or invalid characters) with a clear ValueError
    """
    if not isinstance(raw, str):
        raise ValueError(
            "Ticker must be a string (e.g. RELIANCE, RELIANCE.NS, or RELIANCE.BO)."
        )

    s = raw.strip().upper()
    if not s:
        raise ValueError(
            "Ticker must not be empty. Enter an Indian NSE/BSE ticker "
            "(e.g. RELIANCE, RELIANCE.NS, or RELIANCE.BO)."
        )

    if s.startswith("^"):
        raise ValueError(
            f"Invalid ticker '{s}'. Index symbols are not supported; enter an "
            "Indian NSE/BSE ticker (e.g. RELIANCE, RELIANCE.NS, or RELIANCE.BO)."
        )

    if s.endswith(VALID_SUFFIXES):
        base, suffix = s[:-3], s[-3:]
        if not _INDIAN_SYMBOL_RE.match(base):
            raise ValueError(
                f"Invalid Indian ticker '{s}'. Expected a valid NSE/BSE symbol "
                f"before {suffix} (e.g. RELIANCE.NS or RELIANCE.BO)."
            )
        return f"{base}{suffix}"

    if "." in s:
        raise ValueError(
            f"Invalid ticker '{s}'. Only Indian NSE (.NS) and BSE (.BO) tickers "
            "are supported (e.g. RELIANCE, RELIANCE.NS, or RELIANCE.BO)."
        )

    if not _INDIAN_SYMBOL_RE.match(s):
        raise ValueError(
            f"Invalid ticker '{s}'. Use an Indian NSE/BSE symbol with letters, "
            "digits, '&', or '-' (e.g. RELIANCE, RELIANCE.NS, or RELIANCE.BO)."
        )

    return f"{s}.NS"


def is_valid_indian_ticker(raw: str) -> bool:
    """Return True if `raw` is a valid Indian NSE/BSE ticker input, else False."""
    try:
        validate_indian_ticker(raw)
        return True
    except ValueError:
        return False


def normalize_ticker(raw: str) -> str:
    """Normalise user input to a valid NSE (.NS) or BSE (.BO) yfinance symbol."""
    return validate_indian_ticker(raw)


# Calendar days of history used by the pre-run ticker validation.
# Small window keeps the check fast (a couple of seconds at most).
TICKER_VALIDATE_DAYS = 30


def validate_ticker(ticker: str) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    Fail-fast check run BEFORE the debate: confirm the ticker has recent
    price history on NSE/BSE.  A 30-day window is enough to prove the
    symbol exists and is actively listed.

    Returns (rows, error_message).
    - rows non-empty  → ticker is valid.
    - error_message    → human-readable reason, starts with
      "Ticker not found or renamed" when the symbol genuinely does not
      resolve, or a distinct message when the data source was unreachable
      (so users aren't told to rename a ticker when the network is down).
    """
    end = date.today()
    start = end - timedelta(days=TICKER_VALIDATE_DAYS)
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(start=str(start), end=str(end), auto_adjust=True)
    except Exception as exc:
        log.warning("validate_ticker(%s) network error: %s", ticker, exc)
        # Unreachable source ≠ unknown ticker — say so explicitly.
        return [], (
            f"Could not validate ticker '{ticker}': the exchange data source "
            f"is unreachable ({type(exc).__name__}). Try again in a moment."
        )
    if hist.empty:
        return [], (
            f"Ticker not found or renamed on NSE/BSE: '{ticker}'. "
            "Check the exact symbol (e.g. RELIANCE → RELIANCE.NS) — "
            "the debate was not started."
        )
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


def fetch_price_history(
    ticker: str,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    Returns (rows, error_message).

    Each row: {"date": date, "open": float, "high": float,
               "low": float, "close": float, "volume": int}
    error_message is None on success; a description string on failure.
    """
    max_retries = 2
    backoff_sec = 2
    end = date.today()
    start = end - timedelta(days=PRICE_HISTORY_DAYS)

    # Optional primary source: only when SMARTAPI_* credentials are configured.
    # Any failure falls through to yfinance below. yfinance's `end` is exclusive
    # (no partial bar for today), so stop SmartAPI at yesterday to match.
    if smartapi_client.is_configured():
        sa_rows, sa_err = smartapi_client.fetch_daily_candles(
            ticker, start, end - timedelta(days=1)
        )
        if sa_rows:
            return sa_rows, None
        log.warning(
            "SmartAPI price history unavailable for %s (%s); using yfinance",
            ticker, sa_err,
        )

    t0 = time.perf_counter()
    for attempt in range(max_retries + 1):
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
            elapsed = time.perf_counter() - t0
            print(f"[timing] fetch_price_history({ticker}): {elapsed:.1f}s")
            return rows, None
        except Exception as exc:  # network error, bad ticker, etc.
            if attempt < max_retries:
                log.warning("fetch_price_history(%s) failed (attempt %d/%d): %s",
                            ticker, attempt + 1, max_retries + 1, exc)
                time.sleep(backoff_sec * (attempt + 1))
                continue
            log.warning("fetch_price_history(%s) failed after %d retries: %s",
                        ticker, max_retries + 1, exc)
            elapsed = time.perf_counter() - t0
            print(f"[timing] fetch_price_history({ticker}) failed: {elapsed:.1f}s")
            return [], str(exc)


def fetch_fundamentals(
    ticker: str,
) -> tuple[dict[str, Any], list[str]]:
    """
    Returns (fundamentals_dict, errors).

    fundamentals_dict maps our label → value (could be None if unavailable).
    errors is a list of descriptions for values that could not be fetched.
    """
    t0 = time.perf_counter()
    try:
        info = yf.Ticker(ticker).info
    except Exception as exc:
        log.warning("fetch_fundamentals(%s) failed: %s", ticker, exc)
        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_fundamentals({ticker}) failed: {elapsed:.1f}s")
        return {}, [f"yfinance .info fetch failed for {ticker}: {exc}"]

    result: dict[str, Any] = {}
    errors: list[str] = []

    for label, key in FUNDAMENTAL_KEYS.items():
        val = info.get(key)
        if val is None or val == "None":
            errors.append(f"fundamental '{label}' not available for {ticker}")
        else:
            result[label] = val

    elapsed = time.perf_counter() - t0
    print(f"[timing] fetch_fundamentals({ticker}): {elapsed:.1f}s")
    return result, errors


def get_currency(ticker: str) -> str:
    """Best-effort: return the currency string or 'INR' as fallback."""
    try:
        info = yf.Ticker(ticker).info
        return info.get("currency") or "INR"
    except Exception:
        return "INR"
