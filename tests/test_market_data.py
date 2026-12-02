"""
tests/test_market_data.py
--------------------------
Unit tests for app/tools/market_data.py — all network calls are mocked.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.tools.market_data import fetch_fundamentals, fetch_price_history


# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_history_df(n_rows: int = 5) -> pd.DataFrame:
    """Return a minimal DataFrame that mimics yfinance history output."""
    base = date(2024, 1, 2)
    index = pd.DatetimeIndex(
        [pd.Timestamp(base + timedelta(days=i)) for i in range(n_rows)]
    )
    return pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(n_rows)],
            "High": [105.0 + i for i in range(n_rows)],
            "Low": [98.0 + i for i in range(n_rows)],
            "Close": [102.0 + i for i in range(n_rows)],
            "Volume": [1_000_000 + i * 1000 for i in range(n_rows)],
        },
        index=index,
    )


# ── fetch_price_history ────────────────────────────────────────────────────────


class TestFetchPriceHistory:
    def test_returns_rows_on_success(self):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_history_df(5)

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            rows, err = fetch_price_history("AAPL")

        assert err is None
        assert len(rows) == 5
        assert rows[0]["close"] == 102.0
        assert isinstance(rows[0]["date"], date)

    def test_returns_error_on_empty_history(self):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            rows, err = fetch_price_history("INVALID")

        assert rows == []
        assert err is not None
        assert "empty" in err.lower()

    def test_returns_error_on_exception(self):
        with patch(
            "app.tools.market_data.yf.Ticker", side_effect=Exception("network timeout")
        ):
            rows, err = fetch_price_history("AAPL")

        assert rows == []
        assert "network timeout" in err

    def test_computes_correct_close_values(self):
        """Verify that close values from the DataFrame are surfaced correctly."""
        df = _make_history_df(3)
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = df

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            rows, _ = fetch_price_history("MSFT")

        closes = [r["close"] for r in rows]
        assert closes == [102.0, 103.0, 104.0]


# ── fetch_fundamentals ─────────────────────────────────────────────────────────


class TestFetchFundamentals:
    def test_returns_known_keys(self):
        mock_info = {
            "trailingPE": 28.5,
            "totalRevenue": 400_000_000_000,
            "grossMargins": 0.44,
            "marketCap": 3_000_000_000_000,
            "currency": "USD",
        }
        mock_ticker = MagicMock()
        mock_ticker.info = mock_info

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            result, errors = fetch_fundamentals("AAPL")

        assert "Trailing P/E" in result
        assert result["Trailing P/E"] == 28.5
        assert "Revenue (TTM)" in result
        assert "Gross Margin" in result  # present even though value is raw 0-1

    def test_records_missing_keys_in_errors(self):
        # Only give a couple of keys — others should appear in errors
        mock_ticker = MagicMock()
        mock_ticker.info = {"trailingPE": 15.0}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            result, errors = fetch_fundamentals("XYZ")

        # Most keys are missing → many errors recorded
        assert len(errors) > 5
        assert any("not available" in e for e in errors)

    def test_returns_empty_on_exception(self):
        with patch(
            "app.tools.market_data.yf.Ticker", side_effect=Exception("timeout")
        ):
            result, errors = fetch_fundamentals("AAPL")

        assert result == {}
        assert len(errors) == 1
        assert "timeout" in errors[0]

    def test_none_values_not_included_in_result(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {"trailingPE": None, "forwardPE": 20.0}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            result, errors = fetch_fundamentals("TEST")

        # trailingPE was None → should NOT appear in result
        assert "Trailing P/E" not in result
        assert "Forward P/E" in result
        # the None should be recorded in errors
        assert any("Trailing P/E" in e for e in errors)


# ── Ticker normalisation + pre-run validation (fail fast) ─────────────────────

from app.tools.market_data import normalize_ticker, validate_ticker


class TestNormalizeTicker:
    def test_bare_ticker_gets_nse_suffix(self):
        assert normalize_ticker("reliance") == "RELIANCE.NS"

    def test_ns_ticker_untouched(self):
        assert normalize_ticker("RELIANCE.NS") == "RELIANCE.NS"

    def test_bse_ticker_untouched(self):
        assert normalize_ticker("BAJFINANCL.BO") == "BAJFINANCL.BO"

    def test_ne_typo_becomes_ns(self):
        assert normalize_ticker("RELIANCE.NE") == "RELIANCE.NS"

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            normalize_ticker("   ")

    def test_unsupported_suffix_raises(self):
        with pytest.raises(ValueError, match="Only .NS"):
            normalize_ticker("AAPL.L")
        with pytest.raises(ValueError, match="Only .NS"):
            normalize_ticker("BABA.US")


class TestValidateTicker:
    def test_returns_rows_for_valid_ticker(self):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_history_df(5)
        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            rows, err = validate_ticker("RELIANCE.NS")
        assert err is None
        assert len(rows) == 5
        assert mock_ticker.history.call_args.kwargs.get("auto_adjust") is True

    def test_empty_history_reports_ticker_not_found(self):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()
        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            rows, err = validate_ticker("TOTALLY.BOGUS.NS")
        assert rows == []
        assert err is not None
        assert "ticker not found or renamed" in err.lower()

    def test_unreachable_source_reports_distinct_message(self):
        mock_ticker = MagicMock()
        mock_ticker.history.side_effect = Exception("connexion refused")
        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            rows, err = validate_ticker("RELIANCE.NS")
        assert rows == []
        assert err is not None
        low = err.lower()
        assert "unreachable" in low
        assert "ticker not found" not in low
