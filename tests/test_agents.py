"""
tests/test_agents.py
--------------------
Unit tests for Phase 2 agents (Analyst, Optimist, Skeptic, Judge).

All LLM calls are mocked — tests verify:
  1. Correct structured output is returned and merged into state.
  2. LLM failures are recorded in fetch_errors without raising.
  3. Pass detection (first pass vs rebuttal pass) works correctly.
  4. No-API-key path degrades gracefully.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from app.agents.analyst import run_analyst
from app.agents.judge import run_judge
from app.agents.optimist import run_optimist
from app.agents.skeptic import run_skeptic
from app.graph.state import (
    AnalystBrief,
    Argument,
    Evidence,
    GraphState,
    JudgeVerdict,
    SubScores,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_evidence(n: int = 5) -> list[Evidence]:
    return [
        Evidence(
            id=f"E{i}",
            type="fundamental",
            source="yfinance",
            date=date(2024, 1, 1),
            value_or_text=float(i * 10),
            unit="USD",
            description=f"Metric {i}",
        )
        for i in range(1, n + 1)
    ]


def _base_state(**kwargs) -> GraphState:
    defaults = dict(
        ticker="TEST",
        evidence_pack=_make_evidence(),
        fetch_errors=[],
        trace=[],
    )
    defaults.update(kwargs)
    return GraphState(**defaults)


def _mock_brief() -> AnalystBrief:
    return AnalystBrief(
        positives=["Revenue growing 20% YoY (E1)"],
        risks=["High debt/equity ratio of 78 (E2)"],
        notable_numbers=["P/E of 39 (E3)"],
        data_gaps=["No filing data available"],
    )


def _mock_argument(rebuttal: str | None = None) -> Argument:
    return Argument(
        claims=["Strong revenue growth of 20% YoY supports premium valuation (E1)"],
        rebuttal=rebuttal,
    )


def _mock_verdict() -> JudgeVerdict:
    return JudgeVerdict(
        verdict="HOLD",
        reasoning="The debate is balanced with strong growth offset by high valuation.",
        bull_points=["Revenue growth (E1)", "Margin expansion (E2)", "Market leadership (E3)"],
        bear_points=["High P/E (E3)", "Debt load (E2)", "Slowing growth (E1)"],
        key_risks=["Valuation compression if growth slows"],
        sub_scores=SubScores(
            fundamentals=6.0, growth=7.0, valuation=4.0, sentiment=5.0, technicals=None
        ),
    )


# ── Analyst ────────────────────────────────────────────────────────────────────

class TestRunAnalyst:
    def test_returns_brief_on_success(self):
        brief = _mock_brief()
        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", return_value=(brief, None)):
            result = run_analyst(_base_state())

        assert result["analyst_brief"] == brief
        assert len(result["trace"]) == 1
        assert result["trace"][0].agent == "Analyst"

    def test_records_error_on_llm_failure(self):
        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", return_value=(None, "timeout")):
            result = run_analyst(_base_state())

        assert "analyst_brief" not in result or result.get("analyst_brief") is None
        assert any("timeout" in e for e in result["fetch_errors"])
        assert result["trace"][0].agent == "Analyst"

    def test_skips_when_no_api_key(self):
        with patch("app.agents.analyst.reasoning_client", None):
            result = run_analyst(_base_state())

        assert any("no LLM API key" in e or "OPENROUTER_API_KEY" in e
                   for e in result["fetch_errors"])
        assert result["trace"][0].agent == "Analyst"

    def test_appends_to_existing_trace(self):
        """Trace entries should accumulate, not replace."""
        brief = _mock_brief()
        state = _base_state()
        # Simulate a prior trace entry from Researcher
        from app.graph.state import AgentCall
        prior = AgentCall(
            agent="Researcher", timestamp="2024-01-01T00:00:00+00:00",
            input_summary="ticker=TEST", output_summary="done"
        )
        state = GraphState(**{**state.model_dump(), "trace": [prior]})

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", return_value=(brief, None)):
            result = run_analyst(state)

        assert len(result["trace"]) == 2
        assert result["trace"][0].agent == "Researcher"
        assert result["trace"][1].agent == "Analyst"


# ── Optimist ───────────────────────────────────────────────────────────────────

class TestRunOptimist:
    def test_first_pass_produces_bull_case(self):
        arg = _mock_argument()
        state = _base_state(analyst_brief=_mock_brief())

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(arg, None)):
            result = run_optimist(state)

        assert result["bull_case"] == arg
        assert result["trace"][0].agent == "Optimist"

    def test_rebuttal_pass_detected_when_bear_case_set(self):
        """When bear_case is set, agent name should be Optimist-Rebuttal."""
        arg_with_rebuttal = _mock_argument(rebuttal="Bears overstate the debt risk (E2)")
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(),
            bear_case=_mock_argument(),  # bear_case set → triggers rebuttal pass
        )

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(arg_with_rebuttal, None)):
            result = run_optimist(state)

        assert result["trace"][0].agent == "Optimist-Rebuttal"
        assert result["bull_case"].rebuttal is not None

    def test_records_error_on_llm_failure(self):
        state = _base_state(analyst_brief=_mock_brief())
        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(None, "rate limit")):
            result = run_optimist(state)

        assert any("rate limit" in e for e in result["fetch_errors"])

    def test_skips_when_no_api_key(self):
        with patch("app.agents.optimist.reasoning_client", None):
            result = run_optimist(_base_state())
        assert any("OPENROUTER_API_KEY" in e for e in result["fetch_errors"])


# ── Skeptic ────────────────────────────────────────────────────────────────────

class TestRunSkeptic:
    def test_first_pass_produces_bear_case(self):
        arg = _mock_argument()
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(),  # no rebuttal → first pass
        )

        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(arg, None)):
            result = run_skeptic(state)

        assert result["bear_case"] == arg
        assert result["trace"][0].agent == "Skeptic"

    def test_rebuttal_pass_detected_when_bull_has_rebuttal(self):
        """bull_case.rebuttal set → Skeptic-Rebuttal pass."""
        arg = _mock_argument(rebuttal="The growth rate is decelerating (E1)")
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(rebuttal="Bears overstate risk (E2)"),
            bear_case=_mock_argument(),
        )

        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(arg, None)):
            result = run_skeptic(state)

        assert result["trace"][0].agent == "Skeptic-Rebuttal"

    def test_records_error_on_llm_failure(self):
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(),
        )
        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(None, "timeout")):
            result = run_skeptic(state)

        assert any("timeout" in e for e in result["fetch_errors"])

    def test_skips_when_no_api_key(self):
        with patch("app.agents.skeptic.reasoning_client", None):
            result = run_skeptic(_base_state())
        assert any("OPENROUTER_API_KEY" in e for e in result["fetch_errors"])


# ── Judge ──────────────────────────────────────────────────────────────────────

class TestRunJudge:
    def test_returns_verdict_on_success(self):
        v = _mock_verdict()
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(rebuttal="Counter-point (E1)"),
            bear_case=_mock_argument(rebuttal="Retort (E2)"),
        )

        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", return_value=(v, None)):
            result = run_judge(state)

        assert result["verdict"] == v
        assert result["verdict"].verdict in {"BUY", "HOLD", "AVOID"}
        assert result["trace"][0].agent == "Judge"

    def test_records_error_on_llm_failure(self):
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(),
            bear_case=_mock_argument(),
        )
        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", return_value=(None, "model overloaded")):
            result = run_judge(state)

        assert any("model overloaded" in e for e in result["fetch_errors"])

    def test_skips_when_no_api_key(self):
        with patch("app.agents.judge.reasoning_client", None):
            result = run_judge(_base_state())
        assert any("OPENROUTER_API_KEY" in e for e in result["fetch_errors"])

    def test_verdict_sub_scores_bounds(self):
        """Sub-scores from the mock are within 0-10."""
        v = _mock_verdict()
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(rebuttal="ok (E1)"),
            bear_case=_mock_argument(rebuttal="ok (E2)"),
        )
        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", return_value=(v, None)):
            result = run_judge(state)

        ss = result["verdict"].sub_scores
        for score in [ss.fundamentals, ss.growth, ss.valuation, ss.sentiment, ss.technicals]:
            assert score is None or (0 <= score <= 10)


# ── Workflow smoke test ────────────────────────────────────────────────────────

class TestWorkflow:
    def test_graph_builds_without_error(self):
        """The compiled graph should be importable and have the right nodes."""
        from app.graph.workflow import debate_graph
        # LangGraph compiled graph exposes its nodes
        assert debate_graph is not None

    def test_full_pipeline_with_mocked_llm(self):
        """
        Run the full graph with all LLM calls mocked.
        Verify state flows correctly through every node.
        Phase 1: includes FundamentalsAnalyst, NewsAnalyst, SentimentAnalyst,
        ChartReader, Analyst-merge, then debate pipeline.
        """
        from app.graph.state import FundamentalsBrief, NewsBrief, SentimentBrief

        fund_brief = FundamentalsBrief(
            positives=["Revenue growing 20% YoY (E1)"],
            risks=["High debt (E2)"],
            notable_numbers=["P/E 39 (E3)"],
            data_gaps=[],
        )
        news_brief = NewsBrief(
            recent_developments=["New product launch (E4)"],
            sentiment_signals=["Positive tone (E4)"],
            filing_highlights=[],
            data_gaps=["No 10-K available"],
        )
        sent_brief = SentimentBrief(
            overall_tone="positive",
            key_themes=["Growth (E4)"],
            risk_flags=[],
            data_note="Based on 1 headline. No social-media data.",
        )
        merged_brief = _mock_brief()
        bull_first    = _mock_argument()
        bear_first    = _mock_argument()
        bull_rebuttal = _mock_argument(rebuttal="Bears overstate (E1)")
        bear_rebuttal = _mock_argument(rebuttal="Bulls understate (E2)")
        verdict       = _mock_verdict()

        # Per-module queues so each module's call_structured drains its own list
        fund_queue  = [(fund_brief, None)]
        news_queue  = [(news_brief, None)]
        sent_queue  = [(sent_brief, None)]
        merge_queue = [(merged_brief, None)]
        opt_queue   = [
            (bull_first, None),    # Optimist first pass
            (bull_rebuttal, None), # Optimist rebuttal
        ]
        skep_queue  = [
            (bear_first, None),    # Skeptic first pass
            (bear_rebuttal, None), # Skeptic rebuttal
        ]
        judge_queue = [(verdict, None)]

        def _make_drain(q, fallback):
            def _fn(*a, **kw): return q.pop(0) if q else fallback
            return _fn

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

        from types import SimpleNamespace
        mock_feed = SimpleNamespace(entries=[], bozo=False, bozo_exception=None)

        from app.graph.workflow import debate_graph

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.tools.news.feedparser.parse", return_value=mock_feed), \
             patch("app.tools.edgar.requests.get", side_effect=Exception("skip")), \
             patch("app.agents.researcher.fast_client",          None), \
             patch("app.agents.chart_reader.fast_client",        None), \
             patch("app.agents.fundamentals.reasoning_client",   MagicMock()), \
             patch("app.agents.news_analyst.reasoning_client",   MagicMock()), \
             patch("app.agents.sentiment.fast_client",           MagicMock()), \
             patch("app.agents.analyst.reasoning_client",        MagicMock()), \
             patch("app.agents.optimist.reasoning_client",       MagicMock()), \
             patch("app.agents.skeptic.reasoning_client",        MagicMock()), \
             patch("app.agents.judge.reasoning_client",          MagicMock()), \
             patch("app.agents.fundamentals.call_structured",    side_effect=_make_drain(fund_queue,  (fund_brief, None))), \
             patch("app.agents.news_analyst.call_structured",    side_effect=_make_drain(news_queue,  (news_brief, None))), \
             patch("app.agents.sentiment.call_structured",       side_effect=_make_drain(sent_queue,  (sent_brief, None))), \
             patch("app.agents.analyst.call_structured",         side_effect=_make_drain(merge_queue, (merged_brief, None))), \
             patch("app.agents.optimist.call_structured",        side_effect=_make_drain(opt_queue,   (bull_rebuttal, None))), \
             patch("app.agents.skeptic.call_structured",         side_effect=_make_drain(skep_queue,  (bear_rebuttal, None))), \
             patch("app.agents.judge.call_structured",           side_effect=_make_drain(judge_queue, (verdict, None))):

            result = debate_graph.invoke(GraphState(ticker="TEST"))

        final = GraphState(**result) if isinstance(result, dict) else result

        # All pipeline outputs must be populated
        assert final.fundamentals_brief is not None
        assert final.news_brief is not None
        assert final.sentiment_brief is not None
        assert final.analyst_brief is not None
        assert final.bull_case is not None
        assert final.bear_case is not None
        assert final.verdict is not None
        assert final.verdict.verdict in {"BUY", "HOLD", "AVOID"}
        assert final.confidence is not None
        assert 0 <= final.confidence.score <= 100
        # Phase 1 trace: Researcher + FundamentalsAnalyst + NewsAnalyst +
        # SentimentAnalyst + ChartReader + Analyst + Optimist + Skeptic +
        # OptRebuttal + SkepRebuttal + Judge + FactCheckGate + Confidence = 13
        assert len(final.trace) >= 13
        agent_names = {t.agent for t in final.trace}
        assert "FundamentalsAnalyst" in agent_names
        assert "NewsAnalyst" in agent_names
        assert "SentimentAnalyst" in agent_names
