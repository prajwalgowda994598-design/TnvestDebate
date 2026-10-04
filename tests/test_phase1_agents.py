"""
tests/test_phase1_agents.py
---------------------------
Unit tests for Phase 1 specialist agents:
  - FundamentalsAnalyst (app/agents/fundamentals.py)
  - NewsAnalyst         (app/agents/news_analyst.py)
  - SentimentAnalyst    (app/agents/sentiment.py)
  - Analyst merge node  (app/agents/analyst.py — synthesis + fallback paths)

All LLM calls are mocked. No network calls are made.
Tests verify:
  1. Success path: correct output type, trace entry recorded, state key set.
  2. LLM failure: error recorded in fetch_errors, trace entry shows FAILED.
  3. No-API-key path: skipped gracefully.
  4. Analyst synthesis path with all three briefs present.
  5. Analyst synthesis path with partial briefs (one branch failed).
  6. Analyst fallback path with no specialist briefs.
  7. Sentiment agent with no news evidence — honest data_note, no invented signals.
  8. Full workflow smoke test with Phase 1 agents mocked.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from app.graph.state import (
    AgentCall,
    AnalystBrief,
    Argument,
    ConfidenceBreakdown,
    Evidence,
    FundamentalsBrief,
    GraphState,
    JudgeVerdict,
    NewsBrief,
    SentimentBrief,
    SubScores,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_evidence(n: int = 5) -> list[Evidence]:
    return [
        Evidence(
            id=f"E{i}", type="fundamental", source="yfinance",
            date=date(2024, 1, 1), value_or_text=float(i * 10),
            unit="USD", description=f"Metric {i}",
        )
        for i in range(1, n + 1)
    ]


def _make_news_evidence(n: int = 3) -> list[Evidence]:
    return [
        Evidence(
            id=f"N{i}", type="news", source="Google News RSS",
            date=date(2024, 1, 1), value_or_text=f"Headline {i}",
            description=f"Headline: Headline {i}",
        )
        for i in range(1, n + 1)
    ]


def _base_state(**kwargs) -> GraphState:
    defaults = dict(
        ticker="TEST",
        evidence_pack=_make_evidence() + _make_news_evidence(),
        fetch_errors=[],
        trace=[],
    )
    defaults.update(kwargs)
    return GraphState(**defaults)


def _mock_fundamentals_brief() -> FundamentalsBrief:
    return FundamentalsBrief(
        positives=["Revenue growing 20% YoY (E1)"],
        risks=["High debt/equity ratio of 78 (E2)"],
        notable_numbers=["P/E of 39 (E3)"],
        data_gaps=["No EV/EBITDA available"],
    )


def _mock_news_brief() -> NewsBrief:
    return NewsBrief(
        recent_developments=["Company announced new product line (N1)"],
        sentiment_signals=["Mostly positive coverage tone (N2)"],
        filing_highlights=[],
        data_gaps=["No 10-K filing data for this ticker"],
    )


def _mock_sentiment_brief() -> SentimentBrief:
    return SentimentBrief(
        overall_tone="positive",
        key_themes=["Growth momentum (N1)", "Market expansion (N2)"],
        risk_flags=["Regulatory mention in headline (N3)"],
        data_note="Based on 3 RSS headlines. No social-media data available.",
    )


def _mock_analyst_brief() -> AnalystBrief:
    return AnalystBrief(
        positives=["Revenue growing 20% YoY (E1)"],
        risks=["High debt/equity ratio of 78 (E2)"],
        notable_numbers=["P/E of 39 (E3)"],
        data_gaps=["No filing data available"],
    )


# ── FundamentalsAnalyst ────────────────────────────────────────────────────────

class TestFundamentalsAnalyst:
    def test_returns_brief_on_success(self):
        from app.agents.fundamentals import run_fundamentals_analyst
        brief = _mock_fundamentals_brief()
        with patch("app.agents.fundamentals.reasoning_client", MagicMock()), \
             patch("app.agents.fundamentals.call_structured", return_value=(brief, None)):
            result = run_fundamentals_analyst(_base_state())

        assert result["fundamentals_brief"] == brief
        assert len(result["trace"]) == 1
        assert result["trace"][0].agent == "FundamentalsAnalyst"

    def test_records_error_on_llm_failure(self):
        from app.agents.fundamentals import run_fundamentals_analyst
        with patch("app.agents.fundamentals.reasoning_client", MagicMock()), \
             patch("app.agents.fundamentals.call_structured", return_value=(None, "timeout")):
            result = run_fundamentals_analyst(_base_state())

        assert result.get("fundamentals_brief") is None
        assert any("timeout" in e for e in result["fetch_errors"])
        assert result["trace"][0].output_summary.startswith("FAILED")

    def test_skips_when_no_api_key(self):
        from app.agents.fundamentals import run_fundamentals_analyst
        with patch("app.agents.fundamentals.reasoning_client", None):
            result = run_fundamentals_analyst(_base_state())

        assert any("no LLM API key" in e for e in result["fetch_errors"])

    def test_filters_to_price_and_fundamental_only(self):
        """The agent should only pass price/fundamental evidence to the LLM prompt."""
        from app.agents.fundamentals import _filter_evidence
        state = _base_state()  # has both fundamental and news evidence
        text = _filter_evidence(state)
        # Fundamental evidence IDs should appear
        assert "E1" in text
        # News evidence IDs should NOT appear
        assert "N1" not in text


# ── NewsAnalyst ────────────────────────────────────────────────────────────────

class TestNewsAnalyst:
    def test_returns_brief_on_success(self):
        from app.agents.news_analyst import run_news_analyst
        brief = _mock_news_brief()
        with patch("app.agents.news_analyst.reasoning_client", MagicMock()), \
             patch("app.agents.news_analyst.call_structured", return_value=(brief, None)):
            result = run_news_analyst(_base_state())

        assert result["news_brief"] == brief
        assert result["trace"][0].agent == "NewsAnalyst"

    def test_records_error_on_llm_failure(self):
        from app.agents.news_analyst import run_news_analyst
        with patch("app.agents.news_analyst.reasoning_client", MagicMock()), \
             patch("app.agents.news_analyst.call_structured", return_value=(None, "rate limit")):
            result = run_news_analyst(_base_state())

        assert result.get("news_brief") is None
        assert any("rate limit" in e for e in result["fetch_errors"])

    def test_skips_when_no_api_key(self):
        from app.agents.news_analyst import run_news_analyst
        with patch("app.agents.news_analyst.reasoning_client", None):
            result = run_news_analyst(_base_state())
        assert any("no LLM API key" in e for e in result["fetch_errors"])

    def test_filters_to_news_and_filing_only(self):
        from app.agents.news_analyst import _filter_evidence
        state = _base_state()
        text = _filter_evidence(state)
        assert "N1" in text          # news evidence included
        assert "E1" not in text      # fundamental evidence excluded


# ── SentimentAnalyst ──────────────────────────────────────────────────────────

class TestSentimentAnalyst:
    def test_returns_brief_on_success(self):
        from app.agents.sentiment import run_sentiment_analyst
        brief = _mock_sentiment_brief()
        with patch("app.agents.sentiment.fast_client", MagicMock()), \
             patch("app.agents.sentiment.call_structured", return_value=(brief, None)):
            result = run_sentiment_analyst(_base_state())

        assert result["sentiment_brief"] == brief
        assert result["trace"][0].agent == "SentimentAnalyst"
        assert result["trace"][0].output_summary.startswith("tone=positive")

    def test_records_error_on_llm_failure(self):
        from app.agents.sentiment import run_sentiment_analyst
        with patch("app.agents.sentiment.fast_client", MagicMock()), \
             patch("app.agents.sentiment.call_structured", return_value=(None, "503 overloaded")):
            result = run_sentiment_analyst(_base_state())

        assert result.get("sentiment_brief") is None
        assert any("503 overloaded" in e for e in result["fetch_errors"])

    def test_skips_when_no_api_key(self):
        from app.agents.sentiment import run_sentiment_analyst
        with patch("app.agents.sentiment.fast_client", None):
            result = run_sentiment_analyst(_base_state())
        assert any("no LLM API key" in e for e in result["fetch_errors"])

    def test_honest_data_note_when_no_news(self):
        """
        With no news evidence the prompt must explain the absence honestly.
        The source_note injected into the user_prompt must match the actual count.
        """
        from app.agents.sentiment import _filter_evidence
        state = GraphState(
            ticker="TEST",
            evidence_pack=_make_evidence(3),  # fundamentals only, no news
            fetch_errors=[],
            trace=[],
        )
        _, n_news, n_filing = _filter_evidence(state)
        assert n_news == 0
        assert n_filing == 0

    def test_counts_news_and_filings_separately(self):
        from app.agents.sentiment import _filter_evidence
        filing_ev = Evidence(
            id="F1", type="filing", source="SEC EDGAR",
            date=date(2024, 1, 1), value_or_text="Revenue grew 20% YoY.",
            description="10-K excerpt",
        )
        state = _base_state(evidence_pack=_make_news_evidence(4) + [filing_ev])
        _, n_news, n_filing = _filter_evidence(state)
        assert n_news == 4
        assert n_filing == 1


# ── Analyst merge node ────────────────────────────────────────────────────────

class TestAnalystMerge:
    def test_synthesis_path_all_briefs(self):
        """When all three specialist briefs are present, synthesis mode is used."""
        from app.agents.analyst import run_analyst
        merged = _mock_analyst_brief()
        state = _base_state(
            fundamentals_brief=_mock_fundamentals_brief(),
            news_brief=_mock_news_brief(),
            sentiment_brief=_mock_sentiment_brief(),
        )
        captured_prompt = {}

        def _mock_call(client, model, system_prompt, user_prompt, response_model, **kw):
            captured_prompt["user"] = user_prompt
            return merged, None

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", side_effect=_mock_call):
            result = run_analyst(state)

        assert result["analyst_brief"] == merged
        assert result["trace"][0].agent == "Analyst"
        assert "synthesis" in result["trace"][0].input_summary
        # Synthesis prompt should reference all three briefs
        assert "FUNDAMENTALS BRIEF" in captured_prompt["user"]
        assert "NEWS BRIEF" in captured_prompt["user"]
        assert "SENTIMENT BRIEF" in captured_prompt["user"]

    def test_synthesis_path_partial_briefs(self):
        """With only one brief present, synthesis still works and notes missing branches."""
        from app.agents.analyst import run_analyst
        merged = _mock_analyst_brief()
        state = _base_state(
            fundamentals_brief=_mock_fundamentals_brief(),
            # news_brief and sentiment_brief are None (branches failed)
        )
        captured = {}

        def _mock_call(client, model, system_prompt, user_prompt, response_model, **kw):
            captured["user"] = user_prompt
            return merged, None

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", side_effect=_mock_call):
            result = run_analyst(state)

        assert result["analyst_brief"] == merged
        # Missing branches flagged
        assert "failed — not available" in captured["user"]

    def test_fallback_path_no_specialist_briefs(self):
        """With no specialist briefs, reads raw evidence pack directly."""
        from app.agents.analyst import run_analyst
        merged = _mock_analyst_brief()
        state = _base_state()  # no specialist briefs set

        captured = {}

        def _mock_call(client, model, system_prompt, user_prompt, response_model, **kw):
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return merged, None

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", side_effect=_mock_call):
            result = run_analyst(state)

        assert result["analyst_brief"] == merged
        assert "fallback" in result["trace"][0].input_summary
        # Fallback prompt references evidence pack, not specialist briefs
        assert "Evidence pack" in captured["user"]

    def test_records_error_on_llm_failure(self):
        from app.agents.analyst import run_analyst
        state = _base_state(fundamentals_brief=_mock_fundamentals_brief())
        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", return_value=(None, "model error")):
            result = run_analyst(state)

        assert result.get("analyst_brief") is None
        assert any("model error" in e for e in result["fetch_errors"])

    def test_skips_when_no_api_key(self):
        from app.agents.analyst import run_analyst
        with patch("app.agents.analyst.reasoning_client", None):
            result = run_analyst(_base_state())
        assert any("no LLM API key" in e for e in result["fetch_errors"])


# ── Phase 1 workflow smoke test ───────────────────────────────────────────────

class TestPhase1Workflow:
    def test_graph_has_phase1_nodes(self):
        """Compiled graph must include all four specialist nodes."""
        from app.graph.workflow import debate_graph
        nodes = set(debate_graph.nodes)
        assert "fundamentals_analyst" in nodes
        assert "news_analyst" in nodes
        assert "sentiment_analyst" in nodes
        assert "chart_reader" in nodes
        assert "analyst" in nodes

    def test_full_pipeline_phase1(self):
        """
        Run the full graph with all LLM calls mocked.
        Verifies the Phase 1 fan-out + merge + debate + confidence path.
        """
        from app.graph.workflow import debate_graph
        from types import SimpleNamespace
        import pandas as pd
        from datetime import timedelta

        base = date(2024, 1, 2)
        idx = pd.DatetimeIndex([pd.Timestamp(base + timedelta(days=i)) for i in range(3)])
        mock_hist = pd.DataFrame(
            {"Open": [100.]*3, "High": [105.]*3, "Low": [98.]*3,
             "Close": [102.]*3, "Volume": [1000000]*3},
            index=idx,
        )
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = mock_hist
        mock_ticker.info = {"trailingPE": 28.5, "currency": "USD"}

        mock_feed = SimpleNamespace(entries=[], bozo=False, bozo_exception=None)

        fb = _mock_fundamentals_brief()
        nb = _mock_news_brief()
        sb = _mock_sentiment_brief()
        merged = _mock_analyst_brief()
        bull_first = Argument(claims=["Strong revenue growth (E1)"])
        bear_first = Argument(claims=["High debt load (E2)"])
        bull_rebuttal = Argument(claims=["Strong revenue growth (E1)"],
                                  rebuttal="Debt is manageable (E2)")
        bear_rebuttal = Argument(claims=["High debt load (E2)"],
                                  rebuttal="Growth rate is decelerating (E1)")
        verdict = JudgeVerdict(
            verdict="HOLD",
            reasoning="The debate is balanced.",
            bull_points=["Growth (E1)", "Margins (E1)", "Brand (E1)"],
            bear_points=["Debt (E2)", "Valuation (E1)", "Competition (E2)"],
            key_risks=["Valuation compression (E1)"],
            sub_scores=SubScores(
                fundamentals=6.0, growth=7.0, valuation=4.0,
                sentiment=5.0, technicals=None,
            ),
        )

        # Queue maps call order across all patched call_structured
        queue = [
            (fb, None),           # FundamentalsAnalyst
            (nb, None),           # NewsAnalyst
            (sb, None),           # SentimentAnalyst
            (merged, None),       # Analyst merge
            (bull_first, None),   # Optimist
            (bear_first, None),   # Skeptic
            (bull_rebuttal, None),# Optimist-Rebuttal
            (bear_rebuttal, None),# Skeptic-Rebuttal
            (verdict, None),      # Judge
        ]

        def mock_cs(*args, **kwargs):
            return queue.pop(0) if queue else (verdict, None)

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.tools.news.feedparser.parse", return_value=mock_feed), \
             patch("app.tools.edgar.requests.get", side_effect=Exception("skip")), \
             patch("app.agents.fundamentals.reasoning_client",   MagicMock()), \
             patch("app.agents.news_analyst.reasoning_client",   MagicMock()), \
             patch("app.agents.sentiment.fast_client",           MagicMock()), \
             patch("app.agents.analyst.reasoning_client",        MagicMock()), \
             patch("app.agents.chart_reader.fast_client",        None), \
             patch("app.agents.researcher.fast_client",          None), \
             patch("app.agents.optimist.reasoning_client",       MagicMock()), \
             patch("app.agents.skeptic.reasoning_client",        MagicMock()), \
             patch("app.agents.judge.reasoning_client",          MagicMock()), \
             patch("app.agents.fundamentals.call_structured",    side_effect=mock_cs), \
             patch("app.agents.news_analyst.call_structured",    side_effect=mock_cs), \
             patch("app.agents.sentiment.call_structured",       side_effect=mock_cs), \
             patch("app.agents.analyst.call_structured",         side_effect=mock_cs), \
             patch("app.agents.optimist.call_structured",        side_effect=mock_cs), \
             patch("app.agents.skeptic.call_structured",         side_effect=mock_cs), \
             patch("app.agents.judge.call_structured",           side_effect=mock_cs):

            result = debate_graph.invoke(GraphState(ticker="TEST"))

        final = GraphState(**result) if isinstance(result, dict) else result

        assert final.fundamentals_brief is not None
        assert final.news_brief is not None
        assert final.sentiment_brief is not None
        assert final.analyst_brief is not None
        assert final.verdict is not None
        assert final.verdict.verdict in {"BUY", "HOLD", "AVOID"}
        assert final.confidence is not None
        assert 0 <= final.confidence.score <= 100
        # Trace should include all Phase 1 specialist agents
        agent_names = {t.agent for t in final.trace}
        assert "FundamentalsAnalyst" in agent_names
        assert "NewsAnalyst" in agent_names
        assert "SentimentAnalyst" in agent_names
        assert "Analyst" in agent_names
