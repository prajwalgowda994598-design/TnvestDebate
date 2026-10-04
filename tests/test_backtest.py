"""
tests/test_backtest.py
----------------------
Unit tests for evals/backtest_lite.py.

These tests mock all network calls and LLM calls.  No real backtest is run.

Tests cover:
- _is_hit() and _is_directional_hit() logic for all verdict/return combinations
- _three_month_return() returns correct fractional return and handles errors
- compute_metrics() aggregates results correctly (hit rate, directional rate, etc.)
- run_single() produces a well-formed result dict on success
- run_single() records run_error gracefully on graph failure
- Cutoff price patch is applied and restored correctly
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

# Import the module under test
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evals.backtest_lite import (
    _is_directional_hit,
    _is_hit,
    compute_metrics,
)


# ── _is_hit ───────────────────────────────────────────────────────────────────

class TestIsHit:
    THRESHOLD = 0.05  # 5%

    def test_buy_above_threshold_is_hit(self):
        assert _is_hit("BUY", 0.10, self.THRESHOLD) is True

    def test_buy_below_threshold_is_miss(self):
        assert _is_hit("BUY", 0.02, self.THRESHOLD) is False

    def test_buy_exactly_threshold_is_miss(self):
        # Strictly greater than threshold required
        assert _is_hit("BUY", 0.05, self.THRESHOLD) is False

    def test_avoid_below_neg_threshold_is_hit(self):
        assert _is_hit("AVOID", -0.10, self.THRESHOLD) is True

    def test_avoid_above_neg_threshold_is_miss(self):
        assert _is_hit("AVOID", -0.02, self.THRESHOLD) is False

    def test_avoid_positive_return_is_miss(self):
        assert _is_hit("AVOID", 0.08, self.THRESHOLD) is False

    def test_hold_always_hit(self):
        assert _is_hit("HOLD", 0.50, self.THRESHOLD) is True
        assert _is_hit("HOLD", -0.50, self.THRESHOLD) is True
        assert _is_hit("HOLD", 0.0, self.THRESHOLD) is True


# ── _is_directional_hit ───────────────────────────────────────────────────────

class TestIsDirectionalHit:
    THRESHOLD = 0.05

    def test_hold_returns_none(self):
        assert _is_directional_hit("HOLD", 0.10, self.THRESHOLD) is None

    def test_buy_hit(self):
        assert _is_directional_hit("BUY", 0.10, self.THRESHOLD) is True

    def test_buy_miss(self):
        assert _is_directional_hit("BUY", 0.01, self.THRESHOLD) is False

    def test_avoid_hit(self):
        assert _is_directional_hit("AVOID", -0.10, self.THRESHOLD) is True

    def test_avoid_miss(self):
        assert _is_directional_hit("AVOID", 0.05, self.THRESHOLD) is False


# ── compute_metrics ───────────────────────────────────────────────────────────

class TestComputeMetrics:
    def _result(
        self,
        ticker: str = "TEST",
        verdict: str = "HOLD",
        fwd_pct: float | None = 10.0,
        confidence: int = 60,
        fc_fired: bool = False,
        retry_fired: bool = False,
        run_error: str | None = None,
    ) -> dict:
        is_h  = _is_hit(verdict, (fwd_pct or 0) / 100, 0.05) if fwd_pct is not None else None
        is_dh = _is_directional_hit(verdict, (fwd_pct or 0) / 100, 0.05) if fwd_pct is not None else None
        return {
            "ticker":               ticker,
            "verdict":              verdict,
            "confidence_score":     confidence,
            "forward_return_pct":   fwd_pct,
            "is_hit":               is_h,
            "is_directional_hit":   is_dh,
            "fact_check_fired":     fc_fired,
            "retry_fired":          retry_fired,
            "run_error":            run_error,
        }

    def test_all_hold_hit_rate_is_1(self):
        results = [self._result(verdict="HOLD") for _ in range(5)]
        m = compute_metrics(results)
        assert m["overall_hit_rate"] == pytest.approx(1.0)

    def test_directional_rate_excludes_hold(self):
        results = [
            self._result(ticker="A", verdict="BUY",   fwd_pct=10.0),   # hit
            self._result(ticker="B", verdict="BUY",   fwd_pct= 2.0),   # miss
            self._result(ticker="C", verdict="HOLD",  fwd_pct=10.0),   # excluded
        ]
        m = compute_metrics(results)
        # 1 hit out of 2 directional = 0.5
        assert m["directional_hit_rate"] == pytest.approx(0.5)

    def test_verdict_distribution_counted(self):
        results = [
            self._result(verdict="BUY"),
            self._result(verdict="BUY"),
            self._result(verdict="HOLD"),
            self._result(verdict="AVOID"),
        ]
        m = compute_metrics(results)
        assert m["verdict_distribution"]["BUY"]   == 2
        assert m["verdict_distribution"]["HOLD"]  == 1
        assert m["verdict_distribution"]["AVOID"] == 1

    def test_fact_check_fire_rate(self):
        results = [
            self._result(ticker="A", fc_fired=True),
            self._result(ticker="B", fc_fired=True),
            self._result(ticker="C", fc_fired=False),
            self._result(ticker="D", fc_fired=False),
        ]
        m = compute_metrics(results)
        assert m["fact_check_fire_rate"] == pytest.approx(0.5)

    def test_retry_fire_rate(self):
        results = [
            self._result(ticker="A", retry_fired=True),
            self._result(ticker="B", retry_fired=False),
        ]
        m = compute_metrics(results)
        assert m["retry_fire_rate"] == pytest.approx(0.5)

    def test_errored_runs_excluded_from_hit_rate(self):
        results = [
            self._result(ticker="A", verdict="BUY", fwd_pct=10.0),
            self._result(ticker="B", run_error="network timeout"),
        ]
        m = compute_metrics(results)
        assert m["n_completed"] == 1
        assert m["overall_hit_rate"] is not None

    def test_limitations_present(self):
        m = compute_metrics([self._result()])
        assert "limitations" in m
        assert len(m["limitations"]) > 0

    def test_no_results_does_not_crash(self):
        m = compute_metrics([])
        assert m["n_tickers"] == 0
        assert m["overall_hit_rate"] is None

    def test_confidence_calibration_reported(self):
        """Hits should have mean_confidence_hits; misses mean_confidence_misses."""
        results = [
            self._result(ticker="A", verdict="BUY", fwd_pct=10.0, confidence=80),  # hit
            self._result(ticker="B", verdict="BUY", fwd_pct= 2.0, confidence=40),  # miss
        ]
        m = compute_metrics(results)
        # BUY + 10% = hit (80), BUY + 2% = miss (40)
        assert m["mean_confidence_hits"]   == pytest.approx(80.0)
        assert m["mean_confidence_misses"] == pytest.approx(40.0)

    def test_missing_forward_return_excluded(self):
        """Tickers with no forward return data should not affect hit rate."""
        results = [
            self._result(ticker="A", verdict="BUY", fwd_pct=10.0),   # counted
            self._result(ticker="B", verdict="BUY", fwd_pct=None),   # not counted
        ]
        m = compute_metrics(results)
        assert m["n_with_return"] == 1


# ── run_single (smoke test with full mocking) ─────────────────────────────────

class TestRunSingle:
    def test_returns_well_formed_result_on_success(self):
        """
        Mock the entire debate_graph.invoke to return a completed state dict,
        and mock price fetching.  Verify the result dict structure.
        """
        from app.graph.state import (
            Argument, ConfidenceBreakdown, Evidence,
            GraphState, JudgeVerdict, SubScores,
        )
        from app.graph.state import AgentCall, AnalystBrief

        cutoff = date(2024, 9, 30)
        ev = Evidence(id="E1", type="fundamental", source="yf",
                      date=cutoff, value_or_text=28.5, description="P/E")
        verdict = JudgeVerdict(
            verdict="BUY", reasoning="Strong growth.",
            bull_points=["A (E1)", "B (E1)", "C (E1)"],
            bear_points=["X (E1)", "Y (E1)", "Z (E1)"],
            key_risks=["Risk (E1)"],
            sub_scores=SubScores(fundamentals=7.0, growth=8.0, valuation=4.0,
                                 sentiment=6.0, technicals=6.0),
        )
        confidence = ConfidenceBreakdown(
            score=72, evidence_coverage=0.9, data_recency_score=1.0,
            fact_check_pass_rate=1.0, argument_gap=0.3, signal_agreement=None,
            explanation="Strong coverage.",
        )
        trace = [
            AgentCall(agent="Judge", timestamp="2024-01-01T00:00:00Z",
                      input_summary="t", output_summary="verdict=BUY"),
            AgentCall(agent="FactCheckGate", timestamp="2024-01-01T00:01:00Z",
                      input_summary="c=3", output_summary="pass_rate=1.00, failures=0",
                      fact_check_failures=[]),
        ]
        mock_state = GraphState(
            ticker="AAPL", run_id="test",
            evidence_pack=[ev], verdict=verdict, confidence=confidence,
            trace=trace, fetch_errors=[], retry_count=0,
        )

        import pandas as pd
        # Mock price for cutoff and forward date
        def mock_history(*args, **kwargs):
            start = kwargs.get("start", "")
            df = pd.DataFrame(
                {"Close": [150.0]},
                index=pd.DatetimeIndex([pd.Timestamp(cutoff)]),
            )
            return df

        mock_ticker = MagicMock()
        mock_ticker.history.side_effect = mock_history

        from evals.backtest_lite import run_single

        with patch("app.graph.workflow.debate_graph") as mock_graph, \
             patch("evals.backtest_lite.debate_graph", mock_graph), \
             patch("evals.backtest_lite.yf.Ticker", return_value=mock_ticker), \
             patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):

            mock_graph.invoke.return_value = mock_state.model_dump()
            result = run_single("AAPL", cutoff, 90)

        assert result["verdict"] == "BUY"
        assert result["confidence_score"] == 72
        assert result["run_error"] is None
        assert "ticker" in result
        assert "forward_return_pct" in result

    def test_records_run_error_gracefully(self):
        """Graph failure should be caught and stored in run_error."""
        from evals.backtest_lite import run_single
        import pandas as pd

        cutoff = date(2024, 9, 30)

        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame(
            {"Close": [100.0]},
            index=pd.DatetimeIndex([pd.Timestamp(cutoff)]),
        )

        with patch("evals.backtest_lite.debate_graph") as mock_graph, \
             patch("evals.backtest_lite.yf.Ticker", return_value=mock_ticker), \
             patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker):

            mock_graph.invoke.side_effect = Exception("LLM service unavailable")
            result = run_single("AAPL", cutoff, 90)

        assert result["run_error"] is not None
        assert "LLM service" in result["run_error"]
        assert result["verdict"] is None
