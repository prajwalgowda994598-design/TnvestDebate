"""
tests/test_edgar.py
-------------------
Unit tests for app/tools/edgar.py — all network calls are mocked.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.tools.edgar import fetch_filing_excerpts


class TestEdgarFilings:
    def test_skips_indian_ns_ticker(self):
        excerpts, errors = fetch_filing_excerpts("RELIANCE.NS")

        assert excerpts == []
        assert len(errors) == 1
        assert "Indian" in errors[0] or ".NS" in errors[0]

    def test_skips_indian_bo_ticker(self):
        excerpts, errors = fetch_filing_excerpts("INFY.BO")

        assert excerpts == []
        assert any(".BO" in e or "Indian" in e for e in errors)

    def test_returns_error_when_cik_not_found(self):
        mock_resp = MagicMock()
        mock_resp.text = "<html>No CIK here</html>"
        mock_resp.raise_for_status.return_value = None

        with patch("app.tools.edgar.requests.get", return_value=mock_resp):
            excerpts, errors = fetch_filing_excerpts("AAPL")

        assert excerpts == []
        assert any("CIK not found" in e for e in errors)

    def test_returns_error_on_network_failure(self):
        with patch(
            "app.tools.edgar.requests.get", side_effect=Exception("connection refused")
        ):
            excerpts, errors = fetch_filing_excerpts("AAPL")

        assert excerpts == []
        assert any("connection refused" in e for e in errors)

    def test_returns_excerpts_on_success(self):
        """
        Mock the full chain: CIK lookup → submissions JSON → document fetch.
        """
        # 1. CIK lookup response
        cik_resp = MagicMock()
        cik_resp.text = "CIK=0000320193"
        cik_resp.raise_for_status.return_value = None

        # 2. Submissions JSON response
        submissions_resp = MagicMock()
        submissions_resp.json.return_value = {
            "filings": {
                "recent": {
                    "form": ["10-K", "10-Q"],
                    "accessionNumber": ["0000320193-24-000001", "0000320193-24-000002"],
                    "primaryDocument": ["aapl-20231230.htm", "aapl-20240330.htm"],
                    "filingDate": ["2024-11-01", "2024-05-03"],
                }
            }
        }
        submissions_resp.raise_for_status.return_value = None

        # 3. Document response — enough text to produce excerpts
        doc_text = "<p>" + ("Apple Inc. is a technology company. " * 100) + "</p>"
        doc_resp = MagicMock()
        doc_resp.text = doc_text
        doc_resp.raise_for_status.return_value = None

        responses = [cik_resp, submissions_resp, doc_resp]

        with patch("app.tools.edgar.requests.get", side_effect=responses):
            excerpts, errors = fetch_filing_excerpts("AAPL")

        # Should have extracted excerpts, no errors, and parsed filingDate
        from datetime import date
        assert len(excerpts) > 0
        assert errors == []
        assert all("text" in ex for ex in excerpts)
        assert all(len(ex["text"]) > 50 for ex in excerpts)
        assert excerpts[0]["date"] == date(2024, 11, 1)

    def test_no_form_found_records_error(self):
        """If the submissions JSON has no 10-K, error is recorded."""
        cik_resp = MagicMock()
        cik_resp.text = "CIK=0000320193"
        cik_resp.raise_for_status.return_value = None

        submissions_resp = MagicMock()
        submissions_resp.json.return_value = {
            "filings": {
                "recent": {
                    "form": ["10-Q"],
                    "accessionNumber": ["0000320193-24-000002"],
                    "primaryDocument": ["aapl-20240330.htm"],
                }
            }
        }
        submissions_resp.raise_for_status.return_value = None

        with patch(
            "app.tools.edgar.requests.get", side_effect=[cik_resp, submissions_resp]
        ):
            excerpts, errors = fetch_filing_excerpts("AAPL", form="10-K")

        assert excerpts == []
        assert any("No 10-K filing" in e for e in errors)


class TestEdgarIndianTickerMessage:
    """
    Spec requirement: Indian tickers must record
    'EDGAR unavailable for Indian tickers' (or equivalent) in fetch_errors.
    """

    def test_ns_ticker_records_edgar_unavailable(self):
        """The error message for a .NS ticker must indicate EDGAR is unavailable."""
        excerpts, errors = fetch_filing_excerpts("TCS.NS")

        assert excerpts == []
        assert len(errors) >= 1
        # Spec: "record 'EDGAR unavailable for Indian tickers' in fetch_errors"
        combined = " ".join(errors).lower()
        assert "edgar" in combined
        assert any(
            "indian" in e.lower() or ".ns" in e.lower() or ".bo" in e.lower()
            for e in errors
        )

    def test_bo_ticker_records_edgar_unavailable(self):
        """The error message for a .BO ticker must indicate EDGAR is unavailable."""
        excerpts, errors = fetch_filing_excerpts("HDFC.BO")

        assert excerpts == []
        combined = " ".join(errors).lower()
        assert "edgar" in combined

    def test_us_ticker_does_not_get_indian_skip(self):
        """AAPL must NOT be skipped with the Indian ticker message."""
        # Mock CIK lookup to fail (network call blocked) — but the Indian skip
        # must NOT be the reason.
        cik_resp = MagicMock()
        cik_resp.text = "<html>no CIK</html>"
        cik_resp.raise_for_status.return_value = None

        with patch("app.tools.edgar.requests.get", return_value=cik_resp):
            excerpts, errors = fetch_filing_excerpts("AAPL")

        assert excerpts == []
        # Error must be about CIK, not about Indian tickers
        combined = " ".join(errors).lower()
        assert "indian" not in combined
        assert "cik" in combined or "not found" in combined
