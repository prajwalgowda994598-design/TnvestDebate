"""
tests/test_indicators.py
------------------------
Unit tests for app/tools/indicators.py — pure Python, no mocks needed.

Each test uses synthetic price series with known mathematical outcomes so we
can verify the formulas exactly (or within floating-point tolerance).
"""

from __future__ import annotations

import math

import pytest

from app.tools.indicators import (
    annualised_volatility,
    bollinger_bands,
    compute_all,
    ema,
    macd,
    max_drawdown,
    rsi,
    sma,
    trend_regime,
)

# ── Helpers ────────────────────────────────────────────────────────────────────

def flat(n: int, val: float = 100.0) -> list[float]:
    """n identical prices — SMA = EMA = val, RSI undefined direction."""
    return [val] * n


def rising(n: int, start: float = 100.0, step: float = 1.0) -> list[float]:
    return [start + i * step for i in range(n)]


def falling(n: int, start: float = 200.0, step: float = 1.0) -> list[float]:
    return [start - i * step for i in range(n)]


# ── SMA ───────────────────────────────────────────────────────────────────────

class TestSMA:
    def test_exact_value(self):
        prices = [10.0, 20.0, 30.0]
        assert sma(prices, 3) == pytest.approx(20.0)

    def test_uses_last_n_prices(self):
        prices = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
        assert sma(prices, 3) == pytest.approx(20.0)

    def test_returns_none_when_insufficient(self):
        assert sma([10.0, 20.0], 3) is None

    def test_period_1_returns_last_price(self):
        assert sma([5.0, 10.0, 15.0], 1) == pytest.approx(15.0)

    def test_flat_series(self):
        assert sma(flat(50), 50) == pytest.approx(100.0)


# ── EMA ───────────────────────────────────────────────────────────────────────

class TestEMA:
    def test_flat_series_ema_equals_value(self):
        # EMA of a constant series equals the constant
        assert ema(flat(50), 10) == pytest.approx(100.0, rel=1e-6)

    def test_returns_none_when_insufficient(self):
        assert ema([1.0, 2.0], 5) is None

    def test_rising_series_ema_below_last_price(self):
        # EMA lags price in a rising series
        prices = rising(100)
        e = ema(prices, 20)
        assert e is not None
        assert e < prices[-1]

    def test_ema_period_equals_length(self):
        prices = [1.0, 2.0, 3.0]
        result = ema(prices, 3)
        # When period == len, result is the SMA seed with no extra iterations
        assert result == pytest.approx(2.0)


# ── RSI ───────────────────────────────────────────────────────────────────────

class TestRSI:
    def test_all_gains_returns_100(self):
        # All up days → RSI = 100
        prices = rising(30, step=1.0)
        result = rsi(prices, 14)
        assert result == pytest.approx(100.0)

    def test_all_losses_returns_0(self):
        prices = falling(30, step=1.0)
        result = rsi(prices, 14)
        assert result == pytest.approx(0.0)

    def test_neutral_is_around_50(self):
        # Alternating up/down should produce RSI near 50
        prices = []
        p = 100.0
        for i in range(50):
            p = p + 1.0 if i % 2 == 0 else p - 1.0
            prices.append(p)
        result = rsi(prices, 14)
        assert result is not None
        assert 40 <= result <= 60

    def test_returns_none_when_insufficient(self):
        assert rsi([100.0] * 10, 14) is None

    def test_in_bounds(self):
        prices = rising(50) + falling(20)
        result = rsi(prices)
        assert result is not None
        assert 0 <= result <= 100


# ── MACD ──────────────────────────────────────────────────────────────────────

class TestMACD:
    def test_flat_series_macd_is_zero(self):
        result = macd(flat(100))
        assert result["macd_line"] == pytest.approx(0.0, abs=1e-6)
        assert result["signal"] == pytest.approx(0.0, abs=1e-6)
        assert result["histogram"] == pytest.approx(0.0, abs=1e-6)

    def test_returns_nones_when_insufficient(self):
        result = macd([100.0] * 10)
        assert result["macd_line"] is None

    def test_rising_macd_line_positive(self):
        # In a strongly rising series, fast EMA > slow EMA → macd_line > 0
        prices = rising(100, step=2.0)
        result = macd(prices)
        assert result["macd_line"] is not None
        assert result["macd_line"] > 0

    def test_falling_macd_line_negative(self):
        prices = falling(100, step=2.0)
        result = macd(prices)
        assert result["macd_line"] is not None
        assert result["macd_line"] < 0


# ── Bollinger Bands ───────────────────────────────────────────────────────────

class TestBollingerBands:
    def test_flat_series_bands_symmetric(self):
        result = bollinger_bands(flat(30))
        assert result["upper"] == pytest.approx(100.0, abs=1e-6)
        assert result["middle"] == pytest.approx(100.0, abs=1e-6)
        assert result["lower"] == pytest.approx(100.0, abs=1e-6)

    def test_upper_above_lower(self):
        prices = rising(50) + falling(30)
        result = bollinger_bands(prices)
        assert result["upper"] is not None
        assert result["upper"] > result["lower"]

    def test_middle_is_sma(self):
        prices = list(range(1, 21))  # 1..20
        result = bollinger_bands(prices, period=20)
        expected_sma = sum(range(1, 21)) / 20
        assert result["middle"] == pytest.approx(expected_sma, rel=1e-6)

    def test_returns_nones_when_insufficient(self):
        result = bollinger_bands([100.0] * 5, period=20)
        assert result["upper"] is None


# ── Volatility ────────────────────────────────────────────────────────────────

class TestVolatility:
    def test_flat_series_is_zero(self):
        # Identical prices → zero log returns → zero volatility
        result = annualised_volatility(flat(50))
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_returns_none_when_insufficient(self):
        assert annualised_volatility([100.0]) is None

    def test_higher_variance_higher_vol(self):
        # More volatile series should produce higher annualised vol
        stable  = [100.0 + (i % 2) * 0.01 for i in range(50)]
        volatile = [100.0 + (i % 2) * 5.0  for i in range(50)]
        v_stable   = annualised_volatility(stable)
        v_volatile = annualised_volatility(volatile)
        assert v_volatile > v_stable

    def test_returns_positive_float(self):
        prices = rising(50, step=0.5) + falling(20)
        result = annualised_volatility(prices)
        assert result is not None
        assert result >= 0


# ── Max Drawdown ──────────────────────────────────────────────────────────────

class TestMaxDrawdown:
    def test_monotone_rise_is_zero(self):
        # Strictly rising series → never falls below peak → drawdown = 0
        result = max_drawdown(rising(50))
        assert result == pytest.approx(0.0)

    def test_known_drawdown(self):
        # Peak at 100, trough at 75 → drawdown = -25%
        prices = [50.0, 100.0, 75.0]
        result = max_drawdown(prices)
        assert result == pytest.approx(-25.0, rel=1e-4)

    def test_returns_none_when_insufficient(self):
        assert max_drawdown([100.0]) is None

    def test_is_negative_for_declining_series(self):
        prices = [100.0, 80.0, 60.0, 40.0]
        result = max_drawdown(prices)
        assert result is not None
        assert result < 0


# ── Trend Regime ──────────────────────────────────────────────────────────────

class TestTrendRegime:
    def test_strong_uptrend(self):
        # Long rising series: SMA50 > SMA200 and price > SMA50
        prices = rising(250, step=1.0)
        assert trend_regime(prices) == "uptrend"

    def test_strong_downtrend(self):
        prices = falling(250, step=1.0)
        assert trend_regime(prices) == "downtrend"

    def test_flat_is_sideways(self):
        assert trend_regime(flat(250)) == "sideways"

    def test_short_series_fallback(self):
        # With < 200 bars, falls back to shorter SMAs — should not crash
        result = trend_regime(rising(60))
        assert result in {"uptrend", "downtrend", "sideways"}


# ── compute_all ───────────────────────────────────────────────────────────────

class TestComputeAll:
    def test_returns_all_keys(self):
        expected_keys = {
            "sma_50", "sma_200", "rsi_14",
            "macd_line", "macd_signal", "macd_histogram",
            "bb_upper", "bb_middle", "bb_lower",
            "volatility_pct", "max_drawdown_pct", "trend_regime",
        }
        result = compute_all(rising(250))
        assert set(result.keys()) == expected_keys

    def test_sufficient_data_fills_all_fields(self):
        result = compute_all(rising(250))
        for key, val in result.items():
            assert val is not None, f"{key} should not be None with 250 bars"

    def test_insufficient_data_returns_nones_gracefully(self):
        # Only 5 bars — most indicators can't compute
        result = compute_all([100.0] * 5)
        # SMA 50 and 200 must be None; trend_regime falls back to "sideways"
        assert result["sma_50"] is None
        assert result["sma_200"] is None
        assert result["trend_regime"] == "sideways"

    def test_trend_regime_is_string(self):
        result = compute_all(rising(250))
        assert isinstance(result["trend_regime"], str)
        assert result["trend_regime"] in {"uptrend", "downtrend", "sideways"}
