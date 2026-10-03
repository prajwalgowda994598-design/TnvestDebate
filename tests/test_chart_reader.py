"""
tests/test_chart_reader.py
--------------------------
Unit tests for the Chart Reader agent.

Tests cover:
- Insufficient data path (< MIN_BARS) → fetch_error recorded, no indicators
- Full path with mocked price history → indicators computed + evidence items added
- LLM failure → fallback summary used, no crash
- No API key → fallback summary used
- compute_all values are surfaced as 'technical' Evidence items
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.agents.chart_reader import MIN_BARS, run_chart_reader
from app.graph.state import Evidence, GraphState


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_price_rows(n: int, start: float = 100.0) -> list[dict]:
    base = date(2023, 1, 1)
    return [
        {
            "date": base + timedelta(days=i),
            "open": start + i,
            "high": start + i + 1,
            "low":  start + i - 1,
            "close": start + i,
            "volume": 1_000_000,
        }
        for i in range(n)
    ]


def _make_hist_df(n: int, start: float = 100.0) -> pd.DataFrame:
    rows = _make_price_rows(n, start)
    base = date(2023, 1, 1)
    idx = pd.DatetimeIndex([pd.Timestamp(base + timedelta(days=i)) for i in range(n)])
    return pd.DataFrame(
        {
            "Open":   [start + i for i in range(n)],
            "High":   [start + i + 1 for i in range(n)],
            "Low":    [start + i - 1 for i in range(n)],
            "Close":  [start + i for i in range(n)],
            "Volume": [1_000_000] * n,
        },
        index=idx,
    )


def _base_state() -> GraphState:
    return GraphState(ticker="TEST", evidence_pack=[], fetch_errors=[], trace=[])


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestChartReaderInsufficientData:
    def test_fewer_than_min_bars_records_error(self):
        """With only 10 bars, the agent should skip and record a fetch_error."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(10)
        mock_ticker.info = {}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            result = run_chart_reader(_base_state())

        assert any("Insufficient" in e or "bars available" in e
                   for e in result["fetch_errors"])
        assert result["technicals"] is not None
        assert "Insufficient" in result["technicals"]

    def test_empty_price_history_records_error(self):
        """Empty DataFrame → fetch error + skip."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()
        mock_ticker.info = {}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):
            result = run_chart_reader(_base_state())

        assert any("bars available" in e or "Insufficient" in e or "empty" in e.lower()
                   for e in result["fetch_errors"])


class TestChartReaderFullPath:
    def test_adds_technical_evidence_items(self):
        """With 250 bars, all indicators should compute and appear in evidence_pack."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(250)
        mock_ticker.info = {}

        from app.agents.chart_reader import TechnicalSummary
        mock_summary = TechnicalSummary(
            summary="Uptrend confirmed by SMA alignment.",
            bias="bullish",
            key_signals=["SMA50 above SMA200", "RSI 60 — not overbought"],
        )

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.agents.chart_reader.fast_client", MagicMock()), \
             patch("app.agents.chart_reader.call_structured",
                   return_value=(mock_summary, None)):
            result = run_chart_reader(_base_state())

        tech_items = [e for e in result["evidence_pack"] if e["type"] == "technical"] \
                     if isinstance(result["evidence_pack"][0], dict) \
                     else [e for e in result["evidence_pack"] if e.type == "technical"]

        assert len(tech_items) > 0
        # Should have at least SMA50, RSI, volatility
        descs = [e.description if hasattr(e, "description") else e["description"]
                 for e in tech_items]
        assert any("SMA 50" in d for d in descs)
        assert any("RSI" in d for d in descs)
        assert any("volatility" in d.lower() for d in descs)

    def test_llm_summary_used_when_available(self):
        """When LLM succeeds, its summary should appear in state.technicals."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(250)
        mock_ticker.info = {}

        from app.agents.chart_reader import TechnicalSummary
        mock_summary = TechnicalSummary(
            summary="Strong bullish signal.",
            bias="bullish",
            key_signals=["RSI 65", "MACD positive"],
        )

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.agents.chart_reader.fast_client", MagicMock()), \
             patch("app.agents.chart_reader.call_structured",
                   return_value=(mock_summary, None)):
            result = run_chart_reader(_base_state())

        assert "BULLISH" in result["technicals"] or "bullish" in result["technicals"].lower()
        assert "Strong bullish signal" in result["technicals"]

    def test_llm_failure_uses_fallback_summary(self):
        """LLM failure should not crash — fallback summary used instead."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(250)
        mock_ticker.info = {}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.agents.chart_reader.fast_client", MagicMock()), \
             patch("app.agents.chart_reader.call_structured",
                   return_value=(None, "rate limit exceeded")):
            result = run_chart_reader(_base_state())

        # Fallback summary should mention regime or RSI
        assert result["technicals"] is not None
        assert len(result["technicals"]) > 10
        assert any("rate limit" in e for e in result["fetch_errors"])

    def test_no_api_key_uses_fallback(self):
        """Without API key, fallback summary should be produced cleanly."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(250)
        mock_ticker.info = {}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.agents.chart_reader.fast_client", None):
            result = run_chart_reader(_base_state())

        assert result["technicals"] is not None
        assert len(result["technicals"]) > 10

    def test_trace_entry_recorded(self):
        """A ChartReader trace entry must appear in the trace."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(250)
        mock_ticker.info = {}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.agents.chart_reader.fast_client", None):
            result = run_chart_reader(_base_state())

        assert len(result["trace"]) == 1
        assert result["trace"][0].agent == "ChartReader"

    def test_existing_evidence_preserved(self):
        """Chart reader must not drop pre-existing evidence items."""
        existing_ev = Evidence(
            id="E1", type="fundamental", source="yf",
            date=date(2024, 1, 1), value_or_text=28.5, description="P/E",
        )
        state = GraphState(
            ticker="TEST",
            evidence_pack=[existing_ev],
            fetch_errors=[],
            trace=[],
        )
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_hist_df(250)
        mock_ticker.info = {}

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.agents.chart_reader.fast_client", None):
            result = run_chart_reader(state)

        ids = [e.id if hasattr(e, "id") else e["id"] for e in result["evidence_pack"]]
        assert "E1" in ids
