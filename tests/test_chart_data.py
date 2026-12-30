from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.tools.chart_data import clear_chart_cache, fetch_chart_history


def _history():
    index = pd.DatetimeIndex(["2026-12-01", "2026-12-02"])
    return pd.DataFrame(
        {
            "Open": [1280.0, 1285.0],
            "High": [1290.0, 1295.0],
            "Low": [1275.0, 1280.0],
            "Close": [1284.0, 1292.0],
            "Volume": [1_000_000, 1_100_000],
        },
        index=index,
    )


@pytest.fixture(autouse=True)
def clear_cache():
    clear_chart_cache()
    yield
    clear_chart_cache()


def test_fetches_daily_ohlcv_in_inr():
    ticker = MagicMock()
    ticker.history.return_value = _history()
    with patch("app.tools.chart_data.yf.Ticker", return_value=ticker):
        result = fetch_chart_history("RELIANCE.NS", "3M", "1d")

    assert result["currency"] == "INR"
    assert result["delayed"] is True
    assert len(result["data"]) == 2
    assert result["data"][0]["close"] == 1284.0
    assert result["data"][0]["time"] == "2026-12-01"


def test_empty_history_returns_lookup_error():
    ticker = MagicMock()
    ticker.history.return_value = pd.DataFrame()
    with patch("app.tools.chart_data.yf.Ticker", return_value=ticker):
        with pytest.raises(LookupError, match="No chart data"):
            fetch_chart_history("INVALID.NS", "3M", "1d")


def test_fetch_exception_returns_runtime_error():
    with patch("app.tools.chart_data.yf.Ticker", side_effect=Exception("timeout")):
        with pytest.raises(RuntimeError, match="unavailable"):
            fetch_chart_history("TCS.NS", "1M", "1d")


def test_rejects_bad_range():
    with pytest.raises(ValueError, match="Unsupported range"):
        fetch_chart_history("INFY.NS", "10Y", "1d")


def test_intraday_is_marked_delayed():
    ticker = MagicMock()
    ticker.history.return_value = _history()
    with patch("app.tools.chart_data.yf.Ticker", return_value=ticker):
        result = fetch_chart_history("RELIANCE.NS", "1D", "5m")

    assert result["intraday"] is True
    assert "delayed" in result["warning"].lower()
