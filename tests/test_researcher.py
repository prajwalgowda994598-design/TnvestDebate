"""
tests/test_researcher.py
------------------------
Unit tests for app/agents/researcher.py — all network/tool calls are mocked.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import patch

from app.agents.researcher import EvidenceBuilder, run_researcher
from app.graph.state import GraphState


def _sample_price_rows() -> list[dict]:
    today = date.today()
    return [
        {"date": today - timedelta(days=95), "open": 95.0, "high": 98.0, "low": 94.0, "close": 96.0, "volume": 1000},
        {"date": today - timedelta(days=25), "open": 100.0, "high": 104.0, "low": 99.0, "close": 102.0, "volume": 1200},
        {"date": today, "open": 108.0, "high": 112.0, "low": 107.0, "close": 110.0, "volume": 1500},
    ]


class TestEvidenceBuilder:
    def test_assigns_sequential_ids(self):
        builder = EvidenceBuilder()
        e1 = builder.add("price", "yfinance", date(2025, 1, 1), 100.0, unit="price", description="Close")
        e2 = builder.add("news", "Reuters", date(2025, 1, 2), "Headline", description="Headline")
        assert e1.id == "E1"
        assert e2.id == "E2"
        assert len(builder.items) == 2


class TestRunResearcher:
    def test_us_ticker_collects_all_four_evidence_types(self):
        fundamentals = {
            "Market Cap": 3_000_000_000_000,
            "Trailing P/E": 28.5,
            "Gross Margin": 0.45,
            "Currency": "USD",
            "Sector": "Technology",
        }
        headlines = [
            {"title": "Apple launches new chip", "source": "Reuters", "url": "https://x", "date": date(2025, 1, 10)},
        ]
        excerpts = [
            {"date": date(2024, 11, 1), "form": "10-K", "text": "Apple designs smartphones and personal computers."},
        ]

        with patch("app.agents.researcher.fetch_price_history", return_value=(_sample_price_rows(), None)), \
             patch("app.agents.researcher.fetch_fundamentals", return_value=(fundamentals, [])), \
             patch("app.agents.researcher.fetch_headlines", return_value=(headlines, [])), \
             patch("app.agents.researcher.fetch_filing_excerpts", return_value=(excerpts, [])):
            result = run_researcher(GraphState(ticker="AAPL"))

        pack = result["evidence_pack"]
        types = {ev.type for ev in pack}
        assert types == {"price", "fundamental", "news", "filing"}
        assert [ev.id for ev in pack] == [f"E{i}" for i in range(1, len(pack) + 1)]

        # Gross Margin 0.45 -> 45.0%
        gm = next(ev for ev in pack if ev.description == "Gross Margin")
        assert gm.value_or_text == 45.0
        assert gm.unit == "%"

        # Filing evidence preserved with exact date
        filing = next(ev for ev in pack if ev.type == "filing")
        assert filing.source == "SEC EDGAR"
        assert filing.date == date(2024, 11, 1)

        assert result["fetch_errors"] == []
        assert result["trace"][-1].agent == "Researcher"
        assert "filing=1" in result["trace"][-1].output_summary

    def test_indian_ticker_skips_edgar_gracefully(self):
        fundamentals = {"Trailing P/E": 24.0, "Currency": "INR"}
        headlines = [
            {"title": "Reliance posts quarterly results", "source": "Mint", "url": "https://x", "date": date(2025, 1, 10)},
        ]
        edgar_skip = ["EDGAR filings skipped for RELIANCE.NS: Indian tickers (.NS/.BO) are not listed on SEC EDGAR."]

        with patch("app.agents.researcher.fetch_price_history", return_value=(_sample_price_rows(), None)), \
             patch("app.agents.researcher.fetch_fundamentals", return_value=(fundamentals, [])), \
             patch("app.agents.researcher.fetch_headlines", return_value=(headlines, [])), \
             patch("app.agents.researcher.fetch_filing_excerpts", return_value=([], edgar_skip)):
            result = run_researcher(GraphState(ticker="RELIANCE.NS"))

        types = {ev.type for ev in result["evidence_pack"]}
        assert types == {"price", "fundamental", "news"}
        assert any("EDGAR filings skipped" in e for e in result["fetch_errors"])

    def test_degrades_gracefully_when_all_sources_fail(self):
        with patch("app.agents.researcher.fetch_price_history", return_value=([], "price error")), \
             patch("app.agents.researcher.fetch_fundamentals", return_value=({}, ["fund error"])), \
             patch("app.agents.researcher.fetch_headlines", return_value=([], ["news error"])), \
             patch("app.agents.researcher.fetch_filing_excerpts", return_value=([], ["edgar error"])):
            result = run_researcher(GraphState(ticker="BAD"))

        assert result["evidence_pack"] == []
        assert result["fetch_errors"] == ["price error", "fund error", "news error", "edgar error"]
        assert result["trace"][-1].agent == "Researcher"
