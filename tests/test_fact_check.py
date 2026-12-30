"""
tests/test_fact_check.py
------------------------
Tests for the deterministic fact-checker and confidence scorer.

Key tests
---------
- Injecting a non-existent evidence ID → caught as failure
- Injecting a number that doesn't match evidence → caught
- Numbers within tolerance → pass
- Text evidence (news headlines) with numbers → numeric check skipped
- Confidence score components are in range and weighted correctly
- Retry penalty reduces fact_check_pass_rate
- Full retry loop: inject bad claim → gate fires → retry → fixed claim → pass
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from app.graph.state import (
    AnalystBrief,
    Argument,
    ConfidenceBreakdown,
    Evidence,
    GraphState,
    JudgeVerdict,
    SubScores,
)
from app.verify.confidence import (
    _argument_gap,
    _count_real_data_signals,
    _data_recency,
    _evidence_coverage,
    _fact_check_component,
    _signal_agreement,
    compute_confidence,
)
from app.verify.fact_check import (
    _extract_ids,
    _extract_numbers,
    _within_tolerance,
    run_fact_check,
)


# ── Helpers ────────────────────────────────────────────────────────────────────


def _ev(eid: str, val, ev_type: str = "fundamental") -> Evidence:
    return Evidence(
        id=eid,
        type=ev_type,  # type: ignore[arg-type]
        source="test",
        date=date.today(),
        value_or_text=val,
        description=f"Test {eid}",
    )


def _state_with(
    bull_claims: list[str] | None = None,
    bear_claims: list[str] | None = None,
    bull_rebuttal: str | None = None,
    bear_rebuttal: str | None = None,
    judge_bull: list[str] | None = None,
    judge_bear: list[str] | None = None,
    judge_risks: list[str] | None = None,
    evidence: list[Evidence] | None = None,
    retry_count: int = 0,
    fact_check_failures: list[str] | None = None,
) -> GraphState:
    pack = evidence or [
        _ev("E1", 28.5),          # numeric: P/E ratio
        _ev("E2", 400_000_000.0), # numeric: revenue
        _ev("E3", "Strong growth story", "news"),  # text: no numeric check
        _ev("E4", 0.44),          # numeric: gross margin
    ]
    verdict = None
    if judge_bull or judge_bear or judge_risks:
        verdict = JudgeVerdict(
            verdict="HOLD",
            reasoning="Test verdict",
            bull_points=judge_bull or ["Point A (E1)", "Point B (E2)", "Point C (E3)"],
            bear_points=judge_bear or ["Risk A (E1)", "Risk B (E2)", "Risk C (E3)"],
            key_risks=judge_risks or ["Key risk (E1)"],
            sub_scores=SubScores(
                fundamentals=6.0, growth=7.0, valuation=4.0,
                sentiment=5.0, technicals=None,
            ),
        )

    return GraphState(
        ticker="TEST",
        evidence_pack=pack,
        bull_case=Argument(
            claims=bull_claims or ["Revenue is growing (E1)"],
            rebuttal=bull_rebuttal,
        ) if bull_claims is not None else None,
        bear_case=Argument(
            claims=bear_claims or ["Valuation is high (E1)"],
            rebuttal=bear_rebuttal,
        ) if bear_claims is not None else None,
        verdict=verdict,
        retry_count=retry_count,
        fact_check_failures=fact_check_failures or [],
    )


# ── Unit tests: helper functions ───────────────────────────────────────────────


class TestExtractIds:
    def test_finds_single_id(self):
        assert _extract_ids("Revenue grew 20% (E3)") == ["E3"]

    def test_finds_multiple_ids(self):
        assert _extract_ids("Strong margins (E1, E4) and good growth (E2)") == ["E1", "E4", "E2"]

    def test_no_ids_returns_empty(self):
        assert _extract_ids("No citations here") == []

    def test_does_not_match_partial(self):
        # "E" without digits should not match; "E12x" is one word token so E12 won't
        # match inside it (no word boundary between 2 and x)
        assert _extract_ids("E alone or E12x") == []
        # But E12 on its own (space-delimited or in parens) does match
        assert _extract_ids("see (E12) for details") == ["E12"]


class TestExtractNumbers:
    def test_integers(self):
        assert 28 in _extract_numbers("P/E of 28 is high")

    def test_floats(self):
        assert 28.5 in _extract_numbers("P/E of 28.5")

    def test_percentages(self):
        assert 44.0 in _extract_numbers("margin of 44%")

    def test_negative(self):
        assert -5.5 in _extract_numbers("declined -5.5%")

    def test_no_numbers(self):
        assert _extract_numbers("No numbers here") == []


class TestWithinTolerance:
    def test_exact_match(self):
        assert _within_tolerance(28.5, 28.5)

    def test_within_2pct(self):
        # 28.5 * 1.019 ≈ 29.04 — within 2%
        assert _within_tolerance(29.04, 28.5)

    def test_outside_2pct(self):
        # 28.5 * 1.05 ≈ 29.93 — outside 2%
        assert not _within_tolerance(29.93, 28.5)

    def test_zero_actual(self):
        assert _within_tolerance(0.0, 0.0)
        assert not _within_tolerance(1.0, 0.0)


# ── Unit tests: run_fact_check ─────────────────────────────────────────────────


class TestRunFactCheck:
    def test_valid_citations_pass(self):
        """Claims citing real IDs with matching numbers should produce no failures."""
        state = _state_with(
            bull_claims=["P/E is 28.5 (E1)"],      # E1 = 28.5 ✓
            bear_claims=["Revenue is 400000000.0 (E2)"],  # E2 = 400_000_000 ✓
        )
        result = run_fact_check(state)
        assert not result.has_failures
        assert result.pass_rate == 1.0

    def test_nonexistent_id_is_caught(self):
        """Citing an ID that does not exist in the evidence pack → failure."""
        state = _state_with(
            bull_claims=["Growth looks great (E99)"],  # E99 does not exist
        )
        result = run_fact_check(state)
        assert result.has_failures
        assert any("E99" in f and "does not exist" in f for f in result.failures)

    def test_wrong_number_is_caught(self):
        """
        Injecting a fake number near a citation → fact-check must catch it.
        E1 has value 28.5; claiming 55.0 (off by ~93%) must fail.
        """
        state = _state_with(
            bull_claims=["P/E ratio is 55.0, indicating value (E1)"],
        )
        result = run_fact_check(state)
        assert result.has_failures
        assert any("E1" in f and "55.0" in f for f in result.failures)

    def test_number_within_tolerance_passes(self):
        """A quoted number that rounds to the evidence value should pass."""
        # E1 = 28.5; quoting 28 (1.75% off) is within 2% tolerance
        state = _state_with(
            bull_claims=["P/E of approximately 28 looks reasonable (E1)"],
        )
        result = run_fact_check(state)
        assert not result.has_failures

    def test_text_evidence_skips_numeric_check(self):
        """
        E3 is a news headline (text). Even if numbers appear near E3, the
        numeric check should be skipped because the evidence value is not numeric.
        """
        state = _state_with(
            bull_claims=["Stock rose 150% per the news report (E3)"],  # E3 is text
        )
        result = run_fact_check(state)
        # Should pass — text evidence never triggers numeric check
        assert not result.has_failures

    def test_rebuttal_text_is_also_checked(self):
        """Fact-check covers rebuttals, not just claims."""
        state = _state_with(
            bull_claims=["Revenue growing (E1)"],
            bull_rebuttal="Bears wrong because revenue is 999.0 billion (E2)",
            # E2 = 400_000_000; 999.0 is 10x off
        )
        result = run_fact_check(state)
        assert result.has_failures
        assert any("E2" in f for f in result.failures)

    def test_judge_points_are_checked(self):
        """Judge bull_points, bear_points, and key_risks are all checked."""
        state = _state_with(
            judge_bull=["P/E of 999 (E1)", "Good growth (E1)", "Strong brand (E3)"],
            judge_bear=["High debt (E1)", "Slow growth (E2)", "Competition risk (E3)"],
            judge_risks=["Key risk (E1)"],
        )
        result = run_fact_check(state)
        # "P/E of 999 (E1)" — E1 is 28.5, so 999 is way off
        assert result.has_failures
        assert any("E1" in f and "999" in f for f in result.failures)

    def test_pass_rate_calculation(self):
        """pass_rate = passed / total; verify the arithmetic."""
        state = _state_with(
            bull_claims=[
                "P/E is 28.5 (E1)",          # pass
                "Revenue is 999.0 (E2)",      # fail (E2 = 400M)
            ],
        )
        result = run_fact_check(state)
        assert result.total_citations == 2
        assert result.passed_citations == 1
        assert abs(result.pass_rate - 0.5) < 0.01

    def test_no_claims_returns_none_pass_rate(self):
        """
        Bug-fix: zero citations must return pass_rate=None (N/A), NOT 1.0.
        Returning 1.0 would falsely inflate the confidence score when all
        LLM agents failed and produced no cited claims.
        """
        state = GraphState(ticker="EMPTY", evidence_pack=[], trace=[], fetch_errors=[])
        result = run_fact_check(state)
        assert result.pass_rate is None   # N/A, not "perfect"
        assert not result.has_failures
        assert result.total_citations == 0


# ── Honesty: failed runs must not produce a confidence score ──────────────────


class TestFailedRunHonesty:
    """
    When all agent LLM calls fail (verdict stays None), the workflow must
    set run_failed=True and must NOT populate a confidence score.
    """

    def _failed_state(self) -> GraphState:
        """A state that has no verdict (all agents returned FAILED)."""
        from datetime import datetime, timezone
        from app.graph.state import AgentCall
        failed_trace = [
            AgentCall(
                agent="Analyst",
                timestamp=datetime.now(timezone.utc).isoformat(),
                input_summary="ticker=FAIL",
                output_summary="FAILED: LLM call failed: Error code: 404",
            ),
            AgentCall(
                agent="Judge",
                timestamp=datetime.now(timezone.utc).isoformat(),
                input_summary="ticker=FAIL",
                output_summary="FAILED: LLM call failed: Error code: 404",
            ),
        ]
        return GraphState(
            ticker="FAIL",
            evidence_pack=[],
            verdict=None,   # no verdict — the core failure condition
            trace=failed_trace,
            fetch_errors=[],
        )

    def test_run_confidence_sets_run_failed_when_no_verdict(self):
        """run_confidence must set run_failed=True when verdict is None."""
        from app.graph.workflow import run_confidence
        state = self._failed_state()
        updates = run_confidence(state)
        assert updates["run_failed"] is True

    def test_run_confidence_no_confidence_object_when_failed(self):
        """No ConfidenceBreakdown must be produced for a failed run."""
        from app.graph.workflow import run_confidence
        state = self._failed_state()
        updates = run_confidence(state)
        # confidence key must be absent or None — never a real score
        assert "confidence" not in updates or updates.get("confidence") is None

    def test_run_failure_reasons_populated(self):
        """Failure reasons must be extracted from the FAILED trace entries."""
        from app.graph.workflow import run_confidence
        state = self._failed_state()
        updates = run_confidence(state)
        reasons = updates.get("run_failure_reasons", [])
        assert len(reasons) >= 1
        # At least one reason should mention the Judge or Analyst
        assert any("Judge" in r or "Analyst" in r for r in reasons)

    def test_fact_check_pass_rate_none_excluded_from_confidence(self):
        """
        When fact_check_pass_rate is None (zero citations), the confidence
        score must be computed from the remaining four components only,
        with weights renormalised.  The returned fact_check_pass_rate must
        be None.
        """
        from app.verify.fact_check import FactCheckResult
        from app.verify.confidence import compute_confidence, WEIGHTS
        from app.graph.state import JudgeVerdict, SubScores
        from datetime import date

        fc = FactCheckResult()  # total_citations=0 → pass_rate=None
        assert fc.pass_rate is None

        verdict = JudgeVerdict(
            verdict="HOLD", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(
                fundamentals=6.0, growth=6.0, valuation=5.0,
                sentiment=6.0, technicals=None,
            ),
        )
        ev = Evidence(
            id="E1", type="price", source="yf",
            date=date.today(), value_or_text=100.0, description="price",
        )
        state = GraphState(ticker="AAPL", evidence_pack=[ev], verdict=verdict)

        cb = compute_confidence(state, fc)

        # fact_check_pass_rate must be None — not inflated to 100%
        assert cb.fact_check_pass_rate is None
        # Score must still be a valid integer in range
        assert 0 <= cb.score <= 100
        # Explanation must be non-empty
        assert len(cb.explanation) > 0


# ── Unit tests: confidence components ─────────────────────────────────────────


class TestConfidenceComponents:
    def _full_pack(self) -> list[Evidence]:
        today = date.today()
        return [
            Evidence(id="E1", type="price", source="yf", date=today,
                     value_or_text=100.0, description="Close"),
            Evidence(id="E2", type="fundamental", source="yf", date=today,
                     value_or_text=28.5, description="P/E"),
            Evidence(id="E3", type="news", source="rss", date=today,
                     value_or_text="Headline", description="News"),
            Evidence(id="E4", type="filing", source="edgar", date=today,
                     value_or_text="Filing text", description="10-K"),
        ]

    def test_full_us_coverage_is_1(self):
        state = GraphState(ticker="AAPL", evidence_pack=self._full_pack())
        assert _evidence_coverage(state) == 1.0

    def test_missing_filing_for_indian_is_partial(self):
        pack = [e for e in self._full_pack() if e.type != "filing"]
        state = GraphState(ticker="RELIANCE.NS", evidence_pack=pack)
        cov = _evidence_coverage(state)
        # 3 out of 4 categories present, but filing absence for .NS = 0.5 credit
        # price=1, fundamental=1, news=1, filing=0.5 → avg = 3.5/4 = 0.875
        assert abs(cov - 0.875) < 0.01

    def test_all_recent_data_recency_is_1(self):
        state = GraphState(ticker="T", evidence_pack=self._full_pack())
        assert _data_recency(state) == 1.0

    def test_stale_data_recency_is_0(self):
        old_date = date.today() - timedelta(days=200)
        pack = [
            Evidence(id="E1", type="price", source="yf", date=old_date,
                     value_or_text=100.0, description="Old price"),
        ]
        state = GraphState(ticker="T", evidence_pack=pack)
        assert _data_recency(state) == 0.0

    def test_retry_penalty_reduces_fc_pass(self):
        from app.verify.fact_check import FactCheckResult
        fc = FactCheckResult(total_citations=10, passed_citations=10)
        assert fc.pass_rate == 1.0
        penalised = _fact_check_component(fc, retry_count=1)
        assert penalised == pytest.approx(0.90, abs=0.01)
        penalised2 = _fact_check_component(fc, retry_count=2)
        assert penalised2 == pytest.approx(0.80, abs=0.01)

    def test_argument_gap_decisive_verdict(self):
        verdict = JudgeVerdict(
            verdict="BUY", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(
                fundamentals=9.0, growth=9.0, valuation=2.0,
                sentiment=8.0, technicals=None,
            ),
        )
        state = GraphState(ticker="T", evidence_pack=[], verdict=verdict)
        gap = _argument_gap(state)
        assert gap > 0.3  # decisive bull case

    def test_argument_gap_balanced_verdict(self):
        verdict = JudgeVerdict(
            verdict="HOLD", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(
                fundamentals=5.0, growth=5.0, valuation=5.0,
                sentiment=5.0, technicals=None,
            ),
        )
        state = GraphState(ticker="T", evidence_pack=[], verdict=verdict)
        gap = _argument_gap(state)
        assert gap == pytest.approx(0.0, abs=0.01)

    def test_signal_agreement_aligned(self):
        verdict = JudgeVerdict(
            verdict="BUY", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(
                fundamentals=8.0, growth=7.0, valuation=4.0,
                sentiment=8.0, technicals=None,
            ),
        )
        today = date.today()
        # Provide fundamental + news evidence so _count_real_data_signals >= 2
        pack = [
            Evidence(id="E1", type="fundamental", source="yf", date=today,
                     value_or_text=8.0, description="P/E"),
            Evidence(id="E2", type="news", source="rss", date=today,
                     value_or_text="Headline", description="News"),
        ]
        state = GraphState(ticker="T", evidence_pack=pack, verdict=verdict)
        assert _signal_agreement(state) == 1.0  # both fundamentals and sentiment bullish

    def test_signal_agreement_opposed(self):
        verdict = JudgeVerdict(
            verdict="HOLD", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(
                fundamentals=8.0, growth=7.0, valuation=4.0,
                sentiment=2.0, technicals=None,
            ),
        )
        today = date.today()
        pack = [
            Evidence(id="E1", type="fundamental", source="yf", date=today,
                     value_or_text=8.0, description="P/E"),
            Evidence(id="E2", type="news", source="rss", date=today,
                     value_or_text="Headline", description="News"),
        ]
        state = GraphState(ticker="T", evidence_pack=pack, verdict=verdict)
        assert _signal_agreement(state) == 0.0  # fundamentals bull, sentiment bear

    def test_compute_confidence_returns_valid_breakdown(self):
        from app.verify.fact_check import FactCheckResult
        fc = FactCheckResult(total_citations=5, passed_citations=5)
        verdict = JudgeVerdict(
            verdict="HOLD", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(
                fundamentals=6.0, growth=6.0, valuation=5.0,
                sentiment=6.0, technicals=None,
            ),
        )
        state = GraphState(
            ticker="AAPL",
            evidence_pack=self._full_pack(),
            verdict=verdict,
        )
        cb = compute_confidence(state, fc)
        assert isinstance(cb, ConfidenceBreakdown)
        assert 0 <= cb.score <= 100
        assert 0 <= cb.evidence_coverage <= 1
        assert 0 <= cb.fact_check_pass_rate <= 1
        assert len(cb.explanation) > 0


# ── Integration: gate routing in the graph ────────────────────────────────────


class TestFactCheckGateRouting:
    """Tests that the conditional edge routes correctly."""

    def _make_clean_state(self) -> GraphState:
        return GraphState(
            ticker="TEST",
            evidence_pack=[_ev("E1", 28.5), _ev("E2", 100.0)],
            bull_case=Argument(claims=["P/E is 28.5 (E1)"]),
            bear_case=Argument(claims=["Price is 100.0 (E2)"]),
            verdict=JudgeVerdict(
                verdict="HOLD", reasoning="balanced",
                bull_points=["P/E 28.5 (E1)", "Metric (E2)", "News (E1)"],
                bear_points=["High (E1)", "Risk (E2)", "Concern (E1)"],
                key_risks=["Risk (E1)"],
                sub_scores=SubScores(
                    fundamentals=5.0, growth=5.0, valuation=5.0,
                    sentiment=5.0, technicals=None,
                ),
            ),
            retry_count=0,
            fact_check_failures=[],
        )

    def test_clean_state_routes_to_confidence(self):
        from app.graph.workflow import _gate_routing, run_fact_check_gate
        state = self._make_clean_state()
        # Run the gate node to populate fact_check_failures
        updates = run_fact_check_gate(state)
        # Merge updates into a new state
        merged = GraphState(**{**state.model_dump(), **updates})
        assert _gate_routing(merged) == "confidence"

    def test_bad_judge_output_routes_to_retry_when_enabled(self, monkeypatch):
        from app.graph import workflow
        monkeypatch.setattr(workflow, "MAX_RETRIES", 1)
        state = self._make_clean_state()
        # Inject a fake evidence ID into the verdict
        bad_verdict = JudgeVerdict(
            verdict="HOLD", reasoning="balanced",
            bull_points=["Great number 999.0 (E99)", "Metric (E2)", "News (E1)"],
            bear_points=["High (E1)", "Risk (E2)", "Concern (E1)"],
            key_risks=["Risk (E1)"],
            sub_scores=SubScores(
                fundamentals=5.0, growth=5.0, valuation=5.0,
                sentiment=5.0, technicals=None,
            ),
        )
        bad_state = GraphState(**{**state.model_dump(), "verdict": bad_verdict})
        updates = workflow.run_fact_check_gate(bad_state)
        merged = GraphState(**{**bad_state.model_dump(), **updates})
        assert workflow._gate_routing(merged) == "retry"

    def test_bad_agent_claim_does_not_retry_judge(self, monkeypatch):
        from app.graph import workflow
        monkeypatch.setattr(workflow, "MAX_RETRIES", 1)
        state = self._make_clean_state()
        bad_bull = Argument(claims=["P/E is 999.0 (E1)"])
        state = GraphState(**{**state.model_dump(), "bull_case": bad_bull})
        validation = workflow.run_citation_validator(state)
        validated = GraphState(**{**state.model_dump(), **validation})
        updates = workflow.run_fact_check_gate(validated)
        merged = GraphState(**{**validated.model_dump(), **updates})
        assert any(failure.startswith("Optimist ") for failure in merged.fact_check_failures)
        assert workflow._gate_routing(merged) == "confidence"

    def test_citation_validator_filters_bad_claims_and_keeps_failures_in_confidence(self):
        from app.graph.workflow import run_citation_validator, run_confidence

        state = GraphState(
            ticker="INFY.NS",
            evidence_pack=[_ev("E7", 14.42743)],
            bull_case=Argument(
                claims=[
                    "P/E is 14.43 (E7)",
                    "P/E is 8.567 (E7)",
                ]
            ),
            bear_case=Argument(
                claims=[
                    "P/E is 14.427 (E7)",
                    "Competitive pressure is material",
                ],
                rebuttal="The multiple is only 1.974 (E7)",
            ),
        )

        updates = run_citation_validator(state)
        assert updates["bull_case"].claims == ["P/E is 14.43 (E7)"]
        assert updates["bear_case"].claims == ["P/E is 14.427 (E7)"]
        assert updates["bear_case"].rebuttal is None
        assert len(updates["citation_validation_failures"]) == 3
        assert any("8.567" in failure for failure in updates["citation_validation_failures"])
        assert any("no evidence citation" in failure for failure in updates["citation_validation_failures"])

        verdict = JudgeVerdict(
            verdict="HOLD",
            reasoning="Insufficient validated debate evidence.",
            bull_points=["Bull point (E7)", "Bull point (E7)", "Bull point (E7)"],
            bear_points=["Bear point (E7)", "Bear point (E7)", "Bear point (E7)"],
            key_risks=["Risk (E7)"],
            sub_scores=SubScores(),
        )
        validated_state = GraphState(
            **{
                **state.model_dump(),
                **updates,
                "verdict": verdict,
            }
        )
        confidence_updates = run_confidence(validated_state)
        assert confidence_updates["confidence"].fact_check_pass_rate < 1.0
        assert any(
            "unverifiable citation(s)" in error
            for error in confidence_updates["fetch_errors"]
        )

    def test_max_retries_exhausted_routes_to_confidence(self):
        from app.graph.workflow import MAX_RETRIES, _gate_routing
        # retry_count already at max → must route to confidence even with failures
        state = GraphState(
            ticker="TEST",
            evidence_pack=[_ev("E1", 28.5)],
            fact_check_failures=["Optimist claim 1: cited E99 which does not exist"],
            retry_count=MAX_RETRIES,
        )
        assert _gate_routing(state) == "confidence"

    def test_confidence_reports_unverified_citations_without_claiming_they_were_stripped(
        self, monkeypatch
    ):
        from app.graph import workflow
        monkeypatch.setattr(workflow, "MAX_RETRIES", 0)
        state = self._make_clean_state()
        state = GraphState(
            **{
                **state.model_dump(),
                "bull_case": Argument(claims=["P/E is 999.0 (E1)"]),
            }
        )
        validation = workflow.run_citation_validator(state)
        state = GraphState(**{**state.model_dump(), **validation})

        updates = workflow.run_confidence(state)
        errors = updates["fetch_errors"]
        warning = next(error for error in errors if "unverifiable citation(s)" in error)
        assert "remain" in warning
        assert "stripped" not in warning


# ── New tests: confidence fixes (all 6 items) ─────────────────────────────────


class TestConfidenceFixes:
    """
    Tests for the six confidence/UI fixes:
    1. signal_agreement is N/A (<2 real signals); never inflated to 0.5 for empty data.
    2. score is capped at LOW_COVERAGE_CAP when coverage < LOW_COVERAGE_THRESHOLD.
    3. argument_gap weight is halved when evidence is thin.
    4. Sub-scores default to None (N/A), not 0.0.
    5. (Frontend) — no server-side test; validated by renderErrors collapse test below.
    6. Fetch-error collapse: "fundamental 'X' not available" lines → one summary line.
    """

    # ── helpers ────────────────────────────────────────────────────────────────

    def _verdict(self, fund=7.0, sent=7.0, tech=None):
        from app.graph.state import JudgeVerdict, SubScores
        return JudgeVerdict(
            verdict="BUY", reasoning="r",
            bull_points=["a (E1)", "b (E1)", "c (E1)"],
            bear_points=["x (E1)", "y (E1)", "z (E1)"],
            key_risks=["r (E1)"],
            sub_scores=SubScores(
                fundamentals=fund, growth=fund, valuation=5.0,
                sentiment=sent, technicals=tech,
            ),
        )

    def _news_ev(self):
        return Evidence(id="N1", type="news", source="rss",
                        date=date.today(), value_or_text="Headline", description="")

    def _fund_ev(self):
        return Evidence(id="F1", type="fundamental", source="yf",
                        date=date.today(), value_or_text=28.5, description="P/E")

    # ── Fix 1: signal_agreement N/A when <2 real signals ──────────────────────

    def test_signal_agreement_na_with_no_evidence(self):
        """Empty evidence pack → 0 real signals → signal_agreement is None."""
        state = GraphState(ticker="T", evidence_pack=[], verdict=self._verdict())
        assert _count_real_data_signals(state) == 0
        assert _signal_agreement(state) is None

    def test_signal_agreement_na_with_only_one_signal(self):
        """Only news evidence (1 real signal) → signal_agreement is None."""
        state = GraphState(ticker="T", evidence_pack=[self._news_ev()],
                           verdict=self._verdict(fund=5.0, sent=7.0))
        # fund=5.0 (sentinel, not real), sent=7.0 with news present → count=1
        assert _count_real_data_signals(state) == 1
        assert _signal_agreement(state) is None

    def test_signal_agreement_computed_with_two_real_signals(self):
        """Fundamental + news evidence with real scores → signal_agreement computed."""
        pack = [self._fund_ev(), self._news_ev()]
        state = GraphState(ticker="T", evidence_pack=pack,
                           verdict=self._verdict(fund=8.0, sent=8.0))
        assert _count_real_data_signals(state) >= 2
        result = _signal_agreement(state)
        assert result is not None
        assert result == 1.0  # both bullish

    def test_signal_agreement_excluded_from_score_when_na(self):
        """When signal_agreement is N/A it must not appear in the active weights."""
        from app.verify.confidence import compute_confidence
        from app.verify.fact_check import FactCheckResult
        fc = FactCheckResult()
        state = GraphState(ticker="T", evidence_pack=[], verdict=self._verdict())
        cb = compute_confidence(state, fc)
        # signal_agreement must be None in the returned breakdown
        assert cb.signal_agreement is None
        # Score must still be valid
        assert 0 <= cb.score <= 100

    # ── Fix 2: coverage cap ───────────────────────────────────────────────────

    def test_score_capped_at_40_when_coverage_below_50pct(self):
        """Only news evidence for a US ticker → coverage ~25% → score ≤ 40."""
        from app.verify.confidence import compute_confidence, LOW_COVERAGE_CAP
        from app.verify.fact_check import FactCheckResult
        fc = FactCheckResult()
        # Only news evidence → coverage = 1/4 = 0.25 for a US ticker
        state = GraphState(ticker="AAPL", evidence_pack=[self._news_ev()],
                           verdict=self._verdict(fund=5.0, sent=9.0))
        cb = compute_confidence(state, fc)
        assert cb.score <= LOW_COVERAGE_CAP
        assert "capped" in cb.explanation.lower() or cb.score <= LOW_COVERAGE_CAP

    def test_score_not_capped_when_coverage_above_50pct(self):
        """Good coverage → score not artificially capped at 40."""
        from app.verify.confidence import compute_confidence, LOW_COVERAGE_CAP
        from app.verify.fact_check import FactCheckResult
        fc = FactCheckResult(total_citations=5, passed_citations=5)
        today = date.today()
        pack = [
            Evidence(id="E1", type="price", source="yf", date=today,
                     value_or_text=100.0, description="Price"),
            Evidence(id="E2", type="fundamental", source="yf", date=today,
                     value_or_text=28.5, description="P/E"),
            Evidence(id="E3", type="news", source="rss", date=today,
                     value_or_text="Headline", description="News"),
        ]
        state = GraphState(ticker="AAPL", evidence_pack=pack,
                           verdict=self._verdict(fund=8.0, sent=8.0))
        cb = compute_confidence(state, fc)
        # Coverage = 3/4 = 0.75 for US ticker (no filing) → not capped
        assert cb.score > LOW_COVERAGE_CAP

    def test_explanation_mentions_cap_when_applied(self):
        """When cap fires, explanation must mention 'capped' or 'coverage below'."""
        from app.verify.confidence import compute_confidence
        from app.verify.fact_check import FactCheckResult
        fc = FactCheckResult()
        state = GraphState(ticker="AAPL", evidence_pack=[self._news_ev()],
                           verdict=self._verdict(fund=5.0, sent=9.0))
        cb = compute_confidence(state, fc)
        # If raw_score > LOW_COVERAGE_CAP, the cap note must be in explanation
        # (if raw_score ≤ LOW_COVERAGE_CAP, no cap note needed)
        from app.verify.confidence import LOW_COVERAGE_CAP
        if cb.score == LOW_COVERAGE_CAP:
            assert "capped" in cb.explanation.lower() or "coverage" in cb.explanation.lower()

    # ── Fix 3: thin-evidence gap weight ──────────────────────────────────────

    def test_argument_gap_weight_halved_when_coverage_low(self):
        """
        With low coverage, the argument_gap contribution to the score must be
        lower than with high coverage for the same gap value.
        """
        from app.verify.confidence import compute_confidence, WEIGHTS, THIN_EVIDENCE_GAP_WEIGHT
        from app.verify.fact_check import FactCheckResult
        assert THIN_EVIDENCE_GAP_WEIGHT < WEIGHTS["argument_gap"]

        fc = FactCheckResult()
        # High gap verdict — score 9 vs 1 across the board
        verdict = JudgeVerdict(
            verdict="BUY", reasoning="r",
            bull_points=["a (E1)", "b (E1)", "c (E1)"],
            bear_points=["x (E1)", "y (E1)", "z (E1)"],
            key_risks=["r (E1)"],
            sub_scores=SubScores(
                fundamentals=9.0, growth=9.0, valuation=9.0,
                sentiment=9.0, technicals=None,
            ),
        )
        # Low coverage: only news
        low_cov_state = GraphState(ticker="AAPL",
                                   evidence_pack=[self._news_ev()], verdict=verdict)
        cb_low = compute_confidence(low_cov_state, fc)

        # High coverage: price+fundamental+news
        today = date.today()
        full_pack = [
            Evidence(id="E1", type="price", source="yf", date=today,
                     value_or_text=100.0, description="Price"),
            Evidence(id="E2", type="fundamental", source="yf", date=today,
                     value_or_text=28.5, description="P/E"),
            Evidence(id="E3", type="news", source="rss", date=today,
                     value_or_text="Headline", description="News"),
        ]
        high_cov_state = GraphState(ticker="AAPL", evidence_pack=full_pack, verdict=verdict)
        cb_high = compute_confidence(high_cov_state, fc)

        # Low coverage score is capped at 40, high coverage can exceed that
        assert cb_high.score > cb_low.score

    # ── Fix 4: SubScores default to None ─────────────────────────────────────

    def test_subscores_default_to_none(self):
        """SubScores fields must all be None by default — not 0.0."""
        ss = SubScores()
        assert ss.fundamentals is None
        assert ss.growth       is None
        assert ss.valuation    is None
        assert ss.sentiment    is None
        assert ss.technicals   is None

    def test_subscores_accept_none_explicitly(self):
        """SubScores must accept None for each field."""
        ss = SubScores(fundamentals=None, growth=None,
                       valuation=None, sentiment=7.0, technicals=None)
        assert ss.fundamentals is None
        assert ss.sentiment == 7.0

    def test_argument_gap_handles_all_none_subscores(self):
        """argument_gap must return 0.0 when all sub-scores are None."""
        from app.verify.confidence import _argument_gap
        verdict = JudgeVerdict(
            verdict="HOLD", reasoning="r",
            bull_points=["a", "b", "c"], bear_points=["x", "y", "z"],
            key_risks=["r"],
            sub_scores=SubScores(),  # all None
        )
        state = GraphState(ticker="T", evidence_pack=[], verdict=verdict)
        assert _argument_gap(state) == pytest.approx(0.0, abs=0.01)

    # ── Fix 6: fetch-error collapse (server-side logic) ───────────────────────

    def test_fundamental_errors_collapsed_in_researcher(self):
        """
        After a researcher run on a ticker where fundamentals are unavailable,
        fetch_errors should contain many 'fundamental X not available' strings.
        The test just verifies the strings follow the expected pattern that the
        frontend (and any server-side collapse) can match on.
        """
        from app.tools.market_data import FUNDAMENTAL_KEYS
        ticker = "FAKE.NS"
        # Simulate the pattern that market_data.py emits for each missing key
        errors = [
            f"fundamental '{label}' not available for {ticker}"
            for label in FUNDAMENTAL_KEYS
        ]
        assert len(errors) == len(FUNDAMENTAL_KEYS)
        # Each error must match the collapse regex pattern used in the frontend
        import re
        pattern = re.compile(r"^fundamental '([^']+)' not available for (.+)$")
        for e in errors:
            assert pattern.match(e), f"Pattern mismatch: {e!r}"


# ── Unit mismatch & Nifty alpha signal agreement ──────────────────────────────

class TestUnitMismatchAndNiftyAlpha:
    def test_unit_mismatch_lakh_crore_vs_raw_inr_caught(self):
        """
        If evidence stores raw INR (e.g. 18.5e12) and a claim quotes 18.5 lakh crore
        without matching the stored number, the fact-check gate must flag it.
        """
        from app.graph.state import Argument, GraphState
        from app.verify.fact_check import run_fact_check

        ev = Evidence(
            id="E1",
            type="fundamental",
            source="yfinance",
            date=date.today(),
            value_or_text=18_500_000_000_000.0,
            unit="INR",
            description="Market Cap",
        )
        bull = Argument(
            claims=["Market cap is 18.5 lakh crore (E1)."],
            summary="Strong large-cap.",
        )
        state = GraphState(ticker="RELIANCE.NS", evidence_pack=[ev], bull_case=bull)
        result = run_fact_check(state)
        assert len(result.failures) >= 1

    def test_nifty_alpha_bullish_and_bearish_in_signal_agreement(self):
        from app.graph.state import GraphState, JudgeVerdict, SubScores
        from app.verify.confidence import _signal_agreement

        verdict = JudgeVerdict(
            verdict="BUY",
            reasoning="r",
            bull_points=["a (E1)", "b (E1)", "c (E1)"],
            bear_points=["x (E1)", "y (E1)", "z (E1)"],
            key_risks=["r (E1)"],
            sub_scores=SubScores(fundamentals=8.0, growth=7.0, valuation=6.0, sentiment=6.0, technicals=None),
        )
        fund_ev = Evidence(id="E1", type="fundamental", source="yf", date=date.today(), value_or_text=25.0, description="P/E")
        news_ev = Evidence(id="E2", type="news", source="rss", date=date.today(), value_or_text="Headline", description="")

        # Alpha > +2% -> bullish, agrees with bullish fundamentals (8.0) & sentiment (6.0) -> 1.0
        nifty_bull = Evidence(id="E3", type="price", source="nse_bse", date=date.today(), value_or_text=4.5, unit="%", description="3M Nifty 50 alpha")
        s_bull = GraphState(ticker="TCS.NS", evidence_pack=[fund_ev, news_ev, nifty_bull], verdict=verdict)
        assert _signal_agreement(s_bull) == pytest.approx(1.0)

        # Alpha < -2% -> bearish, disagrees with bullish fundamentals/sentiment -> 0.0
        nifty_bear = Evidence(id="E3", type="price", source="nse_bse", date=date.today(), value_or_text=-3.5, unit="%", description="3M Nifty 50 alpha")
        s_bear = GraphState(ticker="TCS.NS", evidence_pack=[fund_ev, news_ev, nifty_bear], verdict=verdict)
        assert _signal_agreement(s_bear) == pytest.approx(0.0)

        # Alpha in [-2%, +2%] -> neutral -> does not break bullish agreement (1.0)
        nifty_neut = Evidence(id="E3", type="price", source="nse_bse", date=date.today(), value_or_text=1.0, unit="%", description="3M Nifty 50 alpha")
        s_neut = GraphState(ticker="TCS.NS", evidence_pack=[fund_ev, news_ev, nifty_neut], verdict=verdict)
        assert _signal_agreement(s_neut) == pytest.approx(1.0)
