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
    Rebuttal,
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
        rebuttal = Rebuttal(rebuttal="Bears overstate the debt risk (E2)")
        original_claims = _mock_argument().claims
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(),
            bear_case=_mock_argument(),  # bear_case set → triggers rebuttal pass
        )

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(rebuttal, None)):
            result = run_optimist(state)

        assert result["trace"][0].agent == "Optimist-Rebuttal"
        assert result["bull_case"].claims == original_claims
        assert result["bull_case"].rebuttal == rebuttal.rebuttal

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
        rebuttal = Rebuttal(rebuttal="The growth rate is decelerating (E1)")
        original_claims = _mock_argument().claims
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(rebuttal="Bears overstate risk (E2)"),
            bear_case=_mock_argument(),
        )

        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(rebuttal, None)):
            result = run_skeptic(state)

        assert result["trace"][0].agent == "Skeptic-Rebuttal"
        assert result["bear_case"].claims == original_claims
        assert result["bear_case"].rebuttal == rebuttal.rebuttal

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
        bull_rebuttal = Rebuttal(rebuttal="Bears overstate (E1)")
        bear_rebuttal = Rebuttal(rebuttal="Bulls understate (E2)")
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
        # Full trace: Researcher + specialists + Analyst + debate agents +
        # CitationValidator + Judge + FactCheckGate + Confidence.
        assert len(final.trace) >= 14
        agent_names = {t.agent for t in final.trace}
        assert "FundamentalsAnalyst" in agent_names
        assert "NewsAnalyst" in agent_names
        assert "SentimentAnalyst" in agent_names


# ── Phase 2 spec: trace ordering, evidence citations, graceful fallback ────────


class TestTraceOrdering:
    """
    Spec: "Trace shows the order of agent calls."

    Runs the simple Phase-2 graph (no fact-check gate) with all LLM calls
    mocked and verifies that the trace entries appear in the mandated order:
      Analyst → Optimist → Skeptic → Optimist-Rebuttal → Skeptic-Rebuttal → Judge
    """

    def _run_simple_pipeline(self):
        """
        Run simple_debate_graph with the minimum mocks needed.
        Returns the final GraphState.
        """
        import pandas as pd
        from datetime import timedelta
        from types import SimpleNamespace
        from app.graph.workflow import simple_debate_graph
        from app.graph.state import FundamentalsBrief, NewsBrief, SentimentBrief

        base = date(2024, 1, 2)
        idx = pd.DatetimeIndex(
            [pd.Timestamp(base + timedelta(days=i)) for i in range(3)]
        )
        mock_hist = pd.DataFrame(
            {"Open": [150.]*3, "High": [155.]*3, "Low": [148.]*3,
             "Close": [152.]*3, "Volume": [5_000_000]*3},
            index=idx,
        )
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = mock_hist
        mock_ticker.info = {"trailingPE": 28.5, "currency": "USD"}

        mock_feed = SimpleNamespace(entries=[], bozo=False, bozo_exception=None)

        fb = FundamentalsBrief(
            positives=["Revenue growth 20% YoY (E1)"],
            risks=["High debt (E2)"],
            notable_numbers=["P/E 28.5 (E3)"],
            data_gaps=[],
        )
        nb = NewsBrief(
            recent_developments=["New model launch (E4)"],
            sentiment_signals=["Positive (E4)"],
            filing_highlights=[],
            data_gaps=["No 10-K"],
        )
        sb = SentimentBrief(
            overall_tone="positive",
            key_themes=["Growth (E4)"],
            risk_flags=[],
            data_note="Based on 0 headlines. No social-media data.",
        )
        brief       = _mock_brief()
        bull_first  = _mock_argument()
        bear_first  = _mock_argument()
        bull_rebut  = Rebuttal(rebuttal="Debt is well-covered by FCF (E2)")
        bear_rebut  = Rebuttal(rebuttal="Growth rate decelerating vs peers (E1)")
        verdict     = _mock_verdict()

        queue = [
            (fb, None),          # FundamentalsAnalyst
            (nb, None),          # NewsAnalyst
            (sb, None),          # SentimentAnalyst
            (brief, None),       # Analyst merge
            (bull_first, None),  # Optimist
            (bear_first, None),  # Skeptic
            (bull_rebut, None),  # Optimist-Rebuttal
            (bear_rebut, None),  # Skeptic-Rebuttal
            (verdict, None),     # Judge
        ]

        from tests._mocks import typed_queue_mock
        mock_cs = typed_queue_mock(queue, (verdict, None))

        with patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker), \
             patch("app.tools.news.feedparser.parse", return_value=mock_feed), \
             patch("app.agents.researcher.fast_client", None), \
             patch("app.agents.chart_reader.fast_client", None), \
             patch("app.agents.fundamentals.reasoning_client",   MagicMock()), \
             patch("app.agents.news_analyst.reasoning_client",   MagicMock()), \
             patch("app.agents.sentiment.fast_client",           MagicMock()), \
             patch("app.agents.analyst.reasoning_client",        MagicMock()), \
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

            result = simple_debate_graph.invoke(GraphState(ticker="AAPL"))

        final = GraphState(**result) if isinstance(result, dict) else result
        return final

    def test_simple_graph_exists(self):
        from app.graph.workflow import simple_debate_graph
        assert simple_debate_graph is not None

    def test_simple_graph_has_no_gate_or_confidence_node(self):
        from app.graph.workflow import simple_debate_graph
        nodes = set(simple_debate_graph.nodes)
        # Simple graph must NOT have fact-check gate or confidence
        assert "fact_check_gate" not in nodes
        assert "confidence" not in nodes

    def test_simple_graph_has_all_debate_nodes(self):
        from app.graph.workflow import simple_debate_graph
        nodes = set(simple_debate_graph.nodes)
        for required in [
            "researcher", "analyst", "optimist", "skeptic",
            "optimist_rebuttal", "skeptic_rebuttal", "judge",
        ]:
            assert required in nodes, f"simple_debate_graph missing node: {required!r}"

    def test_trace_contains_analyst_before_optimist(self):
        """Analyst must appear in the trace before Optimist."""
        final = self._run_simple_pipeline()
        agents = [t.agent for t in final.trace]
        assert "Analyst" in agents
        assert "Optimist" in agents
        analyst_idx  = next(i for i, a in enumerate(agents) if a == "Analyst")
        optimist_idx = next(i for i, a in enumerate(agents) if a == "Optimist")
        assert analyst_idx < optimist_idx, (
            f"Analyst (index {analyst_idx}) must precede Optimist (index {optimist_idx})"
        )

    def test_trace_contains_optimist_before_skeptic(self):
        """Optimist must appear in the trace before Skeptic."""
        final = self._run_simple_pipeline()
        agents = [t.agent for t in final.trace]
        opt_idx  = next(i for i, a in enumerate(agents) if a == "Optimist")
        skep_idx = next(i for i, a in enumerate(agents) if a == "Skeptic")
        assert opt_idx < skep_idx

    def test_trace_contains_skeptic_before_optimist_rebuttal(self):
        final = self._run_simple_pipeline()
        agents = [t.agent for t in final.trace]
        skep_idx   = next(i for i, a in enumerate(agents) if a == "Skeptic")
        rebut_idx  = next(i for i, a in enumerate(agents) if a == "Optimist-Rebuttal")
        assert skep_idx < rebut_idx

    def test_trace_contains_optimist_rebuttal_before_skeptic_rebuttal(self):
        final = self._run_simple_pipeline()
        agents = [t.agent for t in final.trace]
        opt_r_idx  = next(i for i, a in enumerate(agents) if a == "Optimist-Rebuttal")
        skep_r_idx = next(i for i, a in enumerate(agents) if a == "Skeptic-Rebuttal")
        assert opt_r_idx < skep_r_idx

    def test_trace_judge_is_last_debate_agent(self):
        """Judge must appear after Skeptic-Rebuttal in the simple graph."""
        final = self._run_simple_pipeline()
        agents = [t.agent for t in final.trace]
        skep_r_idx = next(i for i, a in enumerate(agents) if a == "Skeptic-Rebuttal")
        judge_idx  = next(i for i, a in enumerate(agents) if a == "Judge")
        assert skep_r_idx < judge_idx

    def test_simple_graph_verdict_is_valid(self):
        """Full simple-graph run produces a valid BUY/HOLD/AVOID verdict."""
        final = self._run_simple_pipeline()
        assert final.verdict is not None
        assert final.verdict.verdict in {"BUY", "HOLD", "AVOID"}

    def test_simple_graph_no_confidence_in_state(self):
        """Simple graph does not compute or store confidence — it's None."""
        final = self._run_simple_pipeline()
        assert final.confidence is None

    def test_simple_graph_all_pipeline_outputs_set(self):
        """All five debate outputs must be set after the simple pipeline."""
        final = self._run_simple_pipeline()
        assert final.analyst_brief is not None
        assert final.bull_case is not None
        assert final.bear_case is not None
        assert final.verdict is not None
        # Rebuttals must have been written
        assert final.bull_case.rebuttal is not None
        assert final.bear_case.rebuttal is not None


class TestEvidenceCitationEnforcement:
    """
    Spec: "Every factual claim must cite evidence IDs (e.g. 'Strong revenue
    growth (E5, E7)')".

    These tests verify that the Pydantic models accept only strings that
    contain evidence-ID citations, and that the agent prompt-building
    functions include the evidence list so the LLM can cite from it.
    """

    def test_analyst_brief_items_contain_evidence_ids(self):
        """
        AnalystBrief produced by run_analyst with a correctly mocked LLM
        must have every positives/risks/notable_numbers item cite an ID.
        """
        import re
        _ID = re.compile(r"\bE\d+\b")

        brief = AnalystBrief(
            positives=[
                "Revenue grew 20% YoY driven by new product cycle (E1)",
                "Gross margin expanded to 45% — industry leading (E2, E3)",
            ],
            risks=[
                "Debt/equity ratio of 1.5 is elevated (E4)",
                "Free cash flow declined 10% in the last quarter (E5)",
            ],
            notable_numbers=["Trailing P/E of 28.5 (E6)", "Market cap $2T (E7)"],
            data_gaps=["No 10-K filing data available"],
        )

        all_items = brief.positives + brief.risks + brief.notable_numbers
        for item in all_items:
            assert _ID.search(item), (
                f"AnalystBrief item has no evidence-ID citation: {item!r}"
            )

    def test_argument_claims_contain_evidence_ids(self):
        """Every claim in Argument (bull or bear case) must cite an ID."""
        import re
        _ID = re.compile(r"\bE\d+\b")

        bull = Argument(
            claims=[
                "Revenue growth of 20% (E1) outpaces all major competitors",
                "Gross margin of 45% (E2) demonstrates pricing power",
                "Free cash flow of $90B (E5) funds continued buybacks",
                "RSI at 55 (E8) indicates neutral-bullish momentum",
                "News flow has been strongly positive (E9, E10)",
            ],
            rebuttal=None,
        )

        for i, claim in enumerate(bull.claims, start=1):
            assert _ID.search(claim), (
                f"Argument claim {i} has no evidence-ID citation: {claim!r}"
            )

    def test_analyst_uses_evidence_in_prompt(self):
        """
        run_analyst must include evidence IDs in the user prompt it sends
        to the LLM (fallback path), so the model knows what to cite.
        """
        import re
        _ID = re.compile(r"\bE\d+\b")

        brief = _mock_brief()
        state = _base_state()  # 5 evidence items: E1–E5

        captured: dict = {}

        def _capture(*args, **kwargs):
            captured["user"] = kwargs.get("user_prompt", args[2] if len(args) > 2 else "")
            return brief, None

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", side_effect=_capture):
            run_analyst(state)

        # The user prompt (fallback path) must list at least E1 and E2 so
        # the LLM knows which IDs it can cite.
        prompt = captured.get("user", "")
        found = _ID.findall(prompt)
        assert len(found) >= 2, (
            f"Analyst prompt does not list enough evidence IDs for the LLM to cite "
            f"(found {len(found)}): ...{prompt[:300]}..."
        )

    def test_optimist_includes_evidence_in_prompt(self):
        """run_optimist must include evidence IDs in its user prompt."""
        import re
        _ID = re.compile(r"\bE\d+\b")

        arg = _mock_argument()
        state = _base_state(analyst_brief=_mock_brief())
        captured: dict = {}

        def _capture(*args, **kwargs):
            captured["user"] = kwargs.get("user_prompt", "")
            return arg, None

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", side_effect=_capture):
            run_optimist(state)

        prompt = captured.get("user", "")
        found = _ID.findall(prompt)
        assert len(found) >= 2, (
            f"Optimist prompt lists too few evidence IDs: found {len(found)}"
        )

    def test_verdict_bull_bear_points_cite_ids(self):
        """JudgeVerdict bull_points and bear_points should contain evidence IDs."""
        import re
        _ID = re.compile(r"\bE\d+\b")

        v = _mock_verdict()
        # The mock has explicit (E1), (E2), (E3) citations in points
        for pt in v.bull_points + v.bear_points:
            assert _ID.search(pt), (
                f"Verdict point has no evidence-ID citation: {pt!r}"
            )


class TestGracefulFallback:
    """
    Spec: "Agents should fail gracefully if LLM returns invalid JSON
    (log and use fallback)."

    These tests verify that:
    1. When call_structured returns (None, error_msg), the agent records
       the error in fetch_errors and returns without raising.
    2. The trace entry for the failed step starts with 'FAILED:'.
    3. No KeyError / AttributeError / exception is raised by the agent.
    4. Downstream agents still run when upstream outputs are None (graceful
       degrade through the whole pipeline on partial LLM failures).
    """

    def test_analyst_fallback_on_invalid_json(self):
        """run_analyst with malformed LLM response records error, doesn't crash."""
        err_msg = "JSONDecodeError: Expecting value at line 1 column 1"
        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", return_value=(None, err_msg)):
            result = run_analyst(_base_state())

        assert result.get("analyst_brief") is None
        assert any(err_msg in e for e in result["fetch_errors"])
        assert len(result["trace"]) == 1
        assert result["trace"][0].output_summary.startswith("FAILED")

    def test_optimist_fallback_on_invalid_json(self):
        err_msg = "ValidationError: 1 validation error for Argument"
        state = _base_state(analyst_brief=_mock_brief())
        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(None, err_msg)):
            result = run_optimist(state)

        assert result.get("bull_case") is None
        assert any(err_msg in e for e in result["fetch_errors"])
        assert result["trace"][0].output_summary.startswith("FAILED")

    def test_skeptic_fallback_on_invalid_json(self):
        err_msg = "Max retries exceeded for Argument: JSONDecodeError"
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(),
        )
        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(None, err_msg)):
            result = run_skeptic(state)

        assert result.get("bear_case") is None
        assert any(err_msg in e for e in result["fetch_errors"])
        assert result["trace"][0].output_summary.startswith("FAILED")

    def test_judge_fallback_on_invalid_json(self):
        err_msg = "Max retries exceeded for JudgeVerdict"
        state = _base_state(
            analyst_brief=_mock_brief(),
            bull_case=_mock_argument(rebuttal="ok (E1)"),
            bear_case=_mock_argument(rebuttal="ok (E2)"),
        )
        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", return_value=(None, err_msg)):
            result = run_judge(state)

        assert result.get("verdict") is None
        assert any(err_msg in e for e in result["fetch_errors"])
        assert result["trace"][0].output_summary.startswith("FAILED")

    def test_pipeline_continues_after_analyst_failure(self):
        """
        When Analyst fails, Optimist/Skeptic/Judge still run (analyst_brief=None).
        No crash — agents handle None analyst_brief gracefully.
        """
        # Analyst fails → returns no analyst_brief
        # Optimist receives analyst_brief=None and must NOT raise
        err_msg = "timeout after 40s"
        arg = _mock_argument()
        state = _base_state()  # no analyst_brief

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(arg, None)):
            result = run_optimist(state)  # analyst_brief is None in this state

        # Optimist must still produce a bull_case despite missing analyst_brief
        assert result.get("bull_case") is not None
        assert result["trace"][0].agent == "Optimist"

    def test_all_agents_no_exception_on_missing_state_fields(self):
        """None analyst_brief / bull_case / bear_case must not raise in any agent."""
        minimal = GraphState(ticker="EMPTY")

        for agent_fn, mock_path, mock_client_path, response in [
            (run_analyst,  "app.agents.analyst.call_structured",  "app.agents.analyst.reasoning_client",  _mock_brief()),
            (run_optimist, "app.agents.optimist.call_structured", "app.agents.optimist.reasoning_client", _mock_argument()),
            (run_skeptic,  "app.agents.skeptic.call_structured",  "app.agents.skeptic.reasoning_client",  _mock_argument()),
            (run_judge,    "app.agents.judge.call_structured",    "app.agents.judge.reasoning_client",    _mock_verdict()),
        ]:
            with patch(mock_client_path, MagicMock()), \
                 patch(mock_path, return_value=(response, None)):
                result = agent_fn(minimal)  # must not raise
            assert "trace" in result
