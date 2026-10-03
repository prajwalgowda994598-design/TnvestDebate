"""
app/tools/indicators.py
-----------------------
Technical indicators computed entirely in Python — no LLM involved here.

All functions take a list of closing prices (floats, oldest-first) and return
plain floats or dicts.  The LLM only *interprets* the returned numbers in
chart_reader.py; it never computes them.

Indicators
----------
- SMA(n)           — Simple Moving Average over last n prices
- EMA(n)           — Exponential Moving Average
- RSI(14)          — Relative Strength Index
- MACD             — (12,26,9) — returns macd_line, signal, histogram
- Bollinger Bands  — (20, 2σ) — upper, middle, lower
- Volatility       — annualised std dev of daily log returns (252 trading days)
- Max Drawdown     — largest peak-to-trough drop over the full window
- Trend Regime     — "uptrend" / "downtrend" / "sideways" based on SMA50 vs SMA200

Edge cases: all functions return None (or a dict of Nones) if there are not
enough prices.  The caller records this in fetch_errors.
"""

from __future__ import annotations

import math
from typing import Optional


# ── SMA ───────────────────────────────────────────────────────────────────────

def sma(prices: list[float], period: int) -> Optional[float]:
    """Simple moving average of the last `period` closing prices."""
    if len(prices) < period:
        return None
    window = prices[-period:]
    return sum(window) / period


# ── EMA ───────────────────────────────────────────────────────────────────────

def ema(prices: list[float], period: int) -> Optional[float]:
    """
    Exponential moving average.
    Uses the standard multiplier k = 2 / (period + 1).
    Seeds with the SMA of the first `period` values.
    """
    if len(prices) < period:
        return None
    k = 2.0 / (period + 1)
    # seed
    result = sum(prices[:period]) / period
    for price in prices[period:]:
        result = price * k + result * (1 - k)
    return result


def _ema_series(prices: list[float], period: int) -> list[float]:
    """Full EMA series (needed for MACD)."""
    if len(prices) < period:
        return []
    k = 2.0 / (period + 1)
    result = sum(prices[:period]) / period
    series = [result]
    for price in prices[period:]:
        result = price * k + result * (1 - k)
        series.append(result)
    return series


# ── RSI ───────────────────────────────────────────────────────────────────────

def rsi(prices: list[float], period: int = 14) -> Optional[float]:
    """
    Relative Strength Index (Wilder smoothing).
    Returns a value in [0, 100].
    """
    if len(prices) < period + 1:
        return None

    # Compute daily changes
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains  = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]

    # Initial averages (simple mean of first `period` values)
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    # Wilder smoothing for remaining values
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - 100.0 / (1.0 + rs), 2)


# ── MACD ──────────────────────────────────────────────────────────────────────

def macd(
    prices: list[float],
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> dict[str, Optional[float]]:
    """
    MACD indicator.
    Returns {"macd_line": float, "signal": float, "histogram": float}
    or Nones if not enough data.
    """
    empty = {"macd_line": None, "signal": None, "histogram": None}
    if len(prices) < slow + signal_period:
        return empty

    fast_series = _ema_series(prices, fast)
    slow_series = _ema_series(prices, slow)

    # Align: slow_series starts `slow - fast` bars later than fast_series
    offset = slow - fast
    macd_series = [
        fast_series[offset + i] - slow_series[i]
        for i in range(len(slow_series))
    ]

    if len(macd_series) < signal_period:
        return empty

    # Signal line = EMA of MACD series
    k = 2.0 / (signal_period + 1)
    sig = sum(macd_series[:signal_period]) / signal_period
    for val in macd_series[signal_period:]:
        sig = val * k + sig * (1 - k)

    macd_val = macd_series[-1]
    hist = macd_val - sig

    return {
        "macd_line": round(macd_val, 4),
        "signal":    round(sig, 4),
        "histogram": round(hist, 4),
    }


# ── Bollinger Bands ───────────────────────────────────────────────────────────

def bollinger_bands(
    prices: list[float],
    period: int = 20,
    num_std: float = 2.0,
) -> dict[str, Optional[float]]:
    """
    Bollinger Bands: upper, middle (SMA), lower.
    """
    empty = {"upper": None, "middle": None, "lower": None}
    if len(prices) < period:
        return empty
    window = prices[-period:]
    mid = sum(window) / period
    variance = sum((p - mid) ** 2 for p in window) / period
    std = math.sqrt(variance)
    return {
        "upper":  round(mid + num_std * std, 4),
        "middle": round(mid, 4),
        "lower":  round(mid - num_std * std, 4),
    }


# ── Volatility ────────────────────────────────────────────────────────────────

def annualised_volatility(prices: list[float], trading_days: int = 252) -> Optional[float]:
    """
    Annualised volatility = std dev of daily log returns * sqrt(trading_days).
    Returns as a percentage (e.g. 25.3 means 25.3 % p.a.).
    """
    if len(prices) < 2:
        return None
    log_returns = [
        math.log(prices[i] / prices[i - 1])
        for i in range(1, len(prices))
        if prices[i - 1] > 0 and prices[i] > 0
    ]
    if len(log_returns) < 2:
        return None
    n = len(log_returns)
    mean = sum(log_returns) / n
    variance = sum((r - mean) ** 2 for r in log_returns) / (n - 1)
    return round(math.sqrt(variance) * math.sqrt(trading_days) * 100, 2)


# ── Max Drawdown ──────────────────────────────────────────────────────────────

def max_drawdown(prices: list[float]) -> Optional[float]:
    """
    Maximum peak-to-trough drawdown as a percentage (negative number).
    e.g. -23.4 means the worst drawdown was 23.4%.
    """
    if len(prices) < 2:
        return None
    peak = prices[0]
    worst = 0.0
    for p in prices[1:]:
        if p > peak:
            peak = p
        dd = (p - peak) / peak * 100
        if dd < worst:
            worst = dd
    return round(worst, 2)


# ── Trend Regime ──────────────────────────────────────────────────────────────

def trend_regime(prices: list[float]) -> str:
    """
    Simple trend classification using SMA50 vs SMA200.
    Returns: "uptrend", "downtrend", or "sideways".
    Falls back to shorter SMAs when < 200 prices are available.
    """
    s50  = sma(prices, min(50,  len(prices)))
    s200 = sma(prices, min(200, len(prices)))
    last = prices[-1] if prices else None

    if s50 is None or s200 is None or last is None:
        return "sideways"

    gap_pct = abs(s50 - s200) / s200 * 100
    if gap_pct < 1.0:
        # SMAs too close → sideways
        return "sideways"
    if s50 > s200 and last > s50:
        return "uptrend"
    if s50 < s200 and last < s50:
        return "downtrend"
    return "sideways"


# ── Convenience: compute all at once ─────────────────────────────────────────

def compute_all(prices: list[float]) -> dict:
    """
    Compute every indicator and return a flat dict ready to be turned into
    Evidence items by the Chart Reader agent.
    """
    bb = bollinger_bands(prices)
    mc = macd(prices)
    return {
        "sma_50":        sma(prices, 50),
        "sma_200":       sma(prices, 200),
        "rsi_14":        rsi(prices, 14),
        "macd_line":     mc["macd_line"],
        "macd_signal":   mc["signal"],
        "macd_histogram":mc["histogram"],
        "bb_upper":      bb["upper"],
        "bb_middle":     bb["middle"],
        "bb_lower":      bb["lower"],
        "volatility_pct":annualised_volatility(prices),
        "max_drawdown_pct": max_drawdown(prices),
        "trend_regime":  trend_regime(prices),
    }
