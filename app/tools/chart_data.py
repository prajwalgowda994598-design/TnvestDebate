from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

RANGE_PERIODS = {
    "1D": "1d",
    "1W": "5d",
    "1M": "1mo",
    "3M": "3mo",
    "6M": "6mo",
    "1Y": "1y",
    "2Y": "2y",
    "5Y": "5y",
}

_CACHE: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def clear_chart_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def fetch_chart_history(
    ticker: str,
    range_name: str,
    interval: str,
) -> dict[str, Any]:
    range_name = range_name.upper()
    if range_name not in RANGE_PERIODS:
        raise ValueError(
            f"Unsupported range '{range_name}'. Use 1D, 1W, 1M, 3M, 6M, 1Y, 2Y, or 5Y."
        )

    allowed_intervals = {"1m", "5m", "15m", "30m", "1h", "1d"}
    if interval not in allowed_intervals:
        raise ValueError(
            f"Unsupported interval '{interval}'. Use 1m, 5m, 15m, 30m, 1h, or 1d."
        )

    intraday = interval != "1d"
    if range_name == "1D" and interval == "1d":
        interval = "5m"
        intraday = True
    if range_name == "1W" and interval == "1d":
        interval = "1h"
        intraday = True

    cache_key = (ticker, range_name, interval)
    ttl_seconds = 60 if intraday else 300
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached and now - cached[0] < ttl_seconds:
            return cached[1]

    try:
        history = yf.Ticker(ticker).history(
            period=RANGE_PERIODS[range_name],
            interval=interval,
            auto_adjust=True,
        )
    except Exception as exc:
        log.warning("Chart fetch failed for %s: %s", ticker, exc)
        raise RuntimeError(
            f"Exchange data source is unavailable for {ticker}. "
            f"Please try again shortly. ({type(exc).__name__})"
        ) from exc

    if history is None or history.empty:
        raise LookupError(
            f"No chart data was returned for {ticker}. "
            "The ticker may be unavailable or intraday data may be limited."
        )

    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(set(history.columns)):
        raise RuntimeError(f"Chart data from the exchange is incomplete for {ticker}.")

    bars: list[dict[str, Any]] = []
    for index, row in history.iterrows():
        if intraday:
            if isinstance(index, pd.Timestamp):
                stamp = index
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize(timezone.utc)
                time_value: Any = int(stamp.timestamp())
            else:
                time_value = int(datetime.now(timezone.utc).timestamp())
        else:
            time_value = (
                index.strftime("%Y-%m-%d")
                if isinstance(index, pd.Timestamp)
                else str(index)
            )

        bars.append({
            "time": time_value,
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
        })

    result = {
        "ticker": ticker,
        "range": range_name,
        "interval": interval,
        "currency": "INR",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "delayed": True,
        "intraday": intraday,
        "data": bars,
    }
    if intraday:
        result["warning"] = "Intraday NSE/BSE history may be delayed or limited by yfinance."

    with _CACHE_LOCK:
        _CACHE[cache_key] = (now, result)
    return result
