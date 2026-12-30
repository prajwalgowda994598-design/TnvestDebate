"""
tests/test_nse_bse.py
----------------------
Unit tests for app/tools/nse_bse.py (mocked network).
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.tools.nse_bse import (
    INDIA_TICKER_NAMES,
    INDIA_TICKERS,
    NIFTY50_SYMBOL,
    fetch_nifty50_history,
)


class TestIndiaTickers:
    def test_has_20_tickers(self):
        assert len(INDIA_TICKERS) == 20

    def test_all_end_with_ns(self):
        for sym in INDIA_TICKERS:
            assert sym.endswith(".NS")

    def test_short_names_map_matches(self):
        assert len(INDIA_TICKER_NAMES) == len(INDIA_TICKERS)
        assert INDIA_TICKER_NAMES["TCS"] == "Tata Consultancy Services"


class TestFetchNifty50History:
    def test_returns_rows_on_success(self):
        idx = pd.DatetimeIndex([pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")])
        df = pd.DataFrame(
            {
                "Open": [24000.0, 24100.0],
                "High": [24200.0, 24300.0],
                "Low": [23900.0, 24050.0],
                "Close": [24150.0, 24250.0],
                "Volume": [100000, 120000],
            },
            index=idx,
        )
        mock_tk = MagicMock()
        mock_tk.history.return_value = df

        with patch("app.tools.nse_bse.yf.Ticker", return_value=mock_tk) as mock_cls:
            rows, err = fetch_nifty50_history(days=30)

        mock_cls.assert_called_once_with(NIFTY50_SYMBOL)
        assert err is None
        assert len(rows) == 2
        assert rows[0]["date"] == date(2025, 1, 2)
        assert rows[0]["close"] == pytest.approx(24150.0)

    def test_returns_error_on_empty_history(self):
        mock_tk = MagicMock()
        mock_tk.history.return_value = pd.DataFrame()

        with patch("app.tools.nse_bse.yf.Ticker", return_value=mock_tk):
            rows, err = fetch_nifty50_history(days=30)

        assert rows == []
        assert err is not None
        assert "empty" in err.lower()

    def test_returns_error_on_exception(self):
        with patch("app.tools.nse_bse.yf.Ticker", side_effect=RuntimeError("network down")):
            rows, err = fetch_nifty50_history(days=30)

        assert rows == []
        assert err is not None
        assert "network down" in err
