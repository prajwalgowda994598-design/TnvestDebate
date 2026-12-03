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


# ── Researcher evidence-count tests (AAPL ≥8, TCS.NS ≥5) ─────────────────────
# These tests mock the full data layer and verify the Researcher node produces
# the minimum number of evidence items required by Phase 1 success criteria.

import sys
import os

# Allow importing from the investdebate/ root when running pytest from that dir
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)


def _make_full_history_df() -> "pd.DataFrame":
    """Return 365 rows of mock price history (enough for 52w range + 1m/3m change)."""
    base = date(2024, 1, 2)
    n = 365
    index = pd.DatetimeIndex(
        [pd.Timestamp(base + timedelta(days=i)) for i in range(n)]
    )
    return pd.DataFrame(
        {
            "Open":   [150.0 + i * 0.1 for i in range(n)],
            "High":   [155.0 + i * 0.1 for i in range(n)],
            "Low":    [148.0 + i * 0.1 for i in range(n)],
            "Close":  [152.0 + i * 0.1 for i in range(n)],
            "Volume": [50_000_000 for _ in range(n)],
        },
        index=index,
    )


_AAPL_INFO = {
    "trailingPE":        28.5,
    "forwardPE":         25.0,
    "priceToBook":        4.2,
    "totalRevenue":       400_000_000_000,
    "grossMargins":       0.44,
    "operatingMargins":   0.30,
    "profitMargins":      0.26,
    "trailingEps":         6.11,
    "revenueGrowth":       0.05,
    "earningsGrowth":      0.07,
    "debtToEquity":       150.0,
    "currentRatio":         1.1,
    "freeCashflow":       90_000_000_000,
    "dividendYield":       0.0049,
    "fiftyTwoWeekHigh":  199.62,
    "fiftyTwoWeekLow":   124.17,
    "beta":                1.24,
    "marketCap":       3_000_000_000_000,
    "sector":          "Technology",
    "industry":        "Consumer Electronics",
    "country":         "United States",
    "currency":        "USD",
    "longBusinessSummary": "Apple Inc. designs and markets smartphones.",
}

_TCS_INFO = {
    "trailingPE":        23.0,
    "totalRevenue":       2_500_000_000_000,
    "grossMargins":       0.38,
    "operatingMargins":   0.25,
    "profitMargins":      0.19,
    "marketCap":          14_000_000_000_000,
    "sector":             "Technology",
    "industry":           "IT Services",
    "country":            "India",
    "currency":           "INR",
    "longBusinessSummary": "Tata Consultancy Services is an IT services company.",
}


def _make_feed_ns(titles):
    """Minimal feedparser-like feed for Indian ticker news tests."""
    from types import SimpleNamespace
    entries = []
    for t in titles:
        e = SimpleNamespace(
            title=t, link=f"https://example.com/ns/{t[:8]}",
            source=SimpleNamespace(title="Economic Times"),
            published_parsed=(2024, 6, 1, 12, 0, 0, 0, 0, 0),
            updated_parsed=None,
        )
        entries.append(e)
    return SimpleNamespace(entries=entries, bozo=False, bozo_exception=None)


class TestResearcherEvidenceCount:
    """
    Success-criteria tests:
      • AAPL evidence pack has ≥ 8 items
      • TCS.NS evidence pack has ≥ 5 items
    All network calls are mocked; no real API calls occur.
    """

    def _run_researcher(self, ticker, info, with_edgar=True, edgar_responses=None):
        """Helper: mock all three data sources and run the Researcher node."""
        from app.agents.researcher import run_researcher
        from app.graph.state import GraphState

        mock_ticker_obj = MagicMock()
        mock_ticker_obj.history.return_value = _make_full_history_df()
        mock_ticker_obj.info = info

        news_titles = [f"Breaking news about {ticker} number {i}" for i in range(10)]
        mock_feed = _make_feed_ns(news_titles)

        if with_edgar and edgar_responses:
            with (
                patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker_obj),
                patch("app.tools.news.feedparser.parse", return_value=mock_feed),
                patch("app.tools.edgar.requests.get", side_effect=edgar_responses),
            ):
                state = GraphState(ticker=ticker)
                return run_researcher(state)
        else:
            with (
                patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker_obj),
                patch("app.tools.news.feedparser.parse", return_value=mock_feed),
            ):
                state = GraphState(ticker=ticker)
                return run_researcher(state)

    def test_aapl_evidence_pack_has_at_least_8_items(self):
        """AAPL must produce ≥ 8 evidence items (price + fundamentals + news + filing)."""
        # Mock SEC EDGAR responses for AAPL
        cik_resp = MagicMock()
        cik_resp.text = "CIK=0000320193"
        cik_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.raise_for_status.return_value = None
        submissions_resp.json.return_value = {
            "filings": {
                "recent": {
                    "form":             ["10-K"],
                    "accessionNumber":  ["0000320193-24-000001"],
                    "primaryDocument":  ["aapl-20231230.htm"],
                    "filingDate":       ["2024-11-01"],
                }
            }
        }

        doc_text = "<p>" + ("Apple reports record revenue. " * 200) + "</p>"
        doc_resp = MagicMock()
        doc_resp.text = doc_text
        doc_resp.raise_for_status.return_value = None

        result = self._run_researcher(
            "AAPL",
            _AAPL_INFO,
            with_edgar=True,
            edgar_responses=[cik_resp, submissions_resp, doc_resp],
        )

        pack = result["evidence_pack"]
        assert len(pack) >= 8, (
            f"AAPL evidence pack has {len(pack)} items — expected ≥ 8. "
            f"fetch_errors: {result['fetch_errors']}"
        )

    def test_aapl_has_price_fundamental_news_and_filing_evidence(self):
        """AAPL pack must contain all four evidence types."""
        cik_resp = MagicMock()
        cik_resp.text = "CIK=0000320193"
        cik_resp.raise_for_status.return_value = None

        sub_resp = MagicMock()
        sub_resp.raise_for_status.return_value = None
        sub_resp.json.return_value = {
            "filings": {
                "recent": {
                    "form":            ["10-K"],
                    "accessionNumber": ["0000320193-24-000001"],
                    "primaryDocument": ["aapl-20231230.htm"],
                    "filingDate":      ["2024-11-01"],
                }
            }
        }

        doc_resp = MagicMock()
        doc_resp.text = "<p>" + ("AAPL revenue grew significantly. " * 200) + "</p>"
        doc_resp.raise_for_status.return_value = None

        result = self._run_researcher(
            "AAPL", _AAPL_INFO,
            with_edgar=True,
            edgar_responses=[cik_resp, sub_resp, doc_resp],
        )

        pack = result["evidence_pack"]
        types_present = {e.type for e in pack}
        assert "price"       in types_present
        assert "fundamental" in types_present
        assert "news"        in types_present
        assert "filing"      in types_present

    def test_tcs_ns_evidence_pack_has_at_least_5_items(self):
        """TCS.NS must produce ≥ 5 evidence items (EDGAR skipped gracefully)."""
        result = self._run_researcher("TCS.NS", _TCS_INFO, with_edgar=False)

        pack = result["evidence_pack"]
        assert len(pack) >= 5, (
            f"TCS.NS evidence pack has {len(pack)} items — expected ≥ 5. "
            f"fetch_errors: {result['fetch_errors']}"
        )

    def test_tcs_ns_edgar_error_recorded(self):
        """EDGAR must be gracefully skipped for Indian tickers with the right message."""
        result = self._run_researcher("TCS.NS", _TCS_INFO, with_edgar=False)

        errors = result["fetch_errors"]
        assert any(
            "Indian" in e or ".NS" in e or "EDGAR" in e for e in errors
        ), f"Expected EDGAR-skip error for TCS.NS, got: {errors}"

    def test_tcs_ns_has_price_and_fundamental_evidence(self):
        """TCS.NS must have price and fundamental evidence despite no EDGAR."""
        result = self._run_researcher("TCS.NS", _TCS_INFO, with_edgar=False)

        pack = result["evidence_pack"]
        types_present = {e.type for e in pack}
        assert "price"       in types_present
        assert "fundamental" in types_present

    def test_evidence_ids_are_sequential(self):
        """Evidence IDs must follow E1, E2, E3, … pattern."""
        result = self._run_researcher("TCS.NS", _TCS_INFO, with_edgar=False)

        pack = result["evidence_pack"]
        for i, ev in enumerate(pack, start=1):
            assert ev.id == f"E{i}", f"Expected E{i}, got {ev.id}"
