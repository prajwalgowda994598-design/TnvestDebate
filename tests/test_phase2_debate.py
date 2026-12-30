"""
tests/test_phase2_debate.py
---------------------------
Phase 2 success-criteria tests for the Debate Agents.

Spec requirements verified here:
  1. Analyst brief cites ≥3 evidence IDs.
  2. Optimist and Skeptic cases each cite ≥5 evidence IDs.
  3. Judge verdict is BUY, HOLD, or AVOID with non-empty reasoning.
  4. All agent outputs validate against their Pydantic v2 schemas.
  5. Full workflow produces all required outputs end-to-end (mocked LLM).

All LLM calls are mocked — no real API calls occur.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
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
    FundamentalsBrief,
    GraphState,
    JudgeVerdict,
    NewsBrief,
    Rebuttal,
    SentimentBrief,
    SubScores,
)

# ── Evidence-ID extraction helper ─────────────────────────────────────────────

_ID_RE = re.compile(r"\bE\d+\b")


def _count_ids(texts: list[str]) -> int:
    """Return the total number of evidence ID citations across a list of strings."""
    return sum(len(_ID_RE.findall(t)) for t in texts)


def _all_ids_in(texts: list[str]) -> set[str]:
    """Return the set of all unique evidence IDs cited in a list of strings."""
    ids: set[str] = set()
    for t in texts:
        ids.update(_ID_RE.findall(t))
    return ids


# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_rich_evidence(n: int = 12) -> list[Evidence]:
    """
    Make a rich evidence pack with price, fundamental, news, and filing types.
    Enough items to satisfy the ≥5 citation requirement for Optimist/Skeptic.
    """
    pack: list[Evidence] = []
    pack.append(Evidence(
        id="E1", type="price", source="yfinance",
        date=date(2024, 6, 1), value_or_text=182.52, unit="USD",
        description="Latest closing price",
    ))
    pack.append(Evidence(
        id="E2", type="price", source="yfinance",
        date=date(2024, 6, 1), value_or_text=199.62, unit="USD",
        description="52-week high (from price history)",
    ))
    pack.append(Evidence(
        id="E3", type="price", source="yfinance",
        date=date(2024, 6, 1), value_or_text=124.17, unit="USD",
        description="52-week low (from price history)",
    ))
    pack.append(Evidence(
        id="E4", type="fundamental", source="yfinance",
        date=date(2024, 6, 1), value_or_text=28.5, unit="ratio",
        description="Trailing P/E",
    ))
    pack.append(Evidence(
        id="E5", type="fundamental", source="yfinance",
        date=date(2024, 6, 1), value_or_text=400_000_000_000.0, unit="USD",
        description="Revenue (TTM)",
    ))
    pack.append(Evidence(
        id="E6", type="fundamental", source="yfinance",
        date=date(2024, 6, 1), value_or_text=44.0, unit="%",
        description="Gross Margin",
    ))
    pack.append(Evidence(
        id="E7", type="fundamental", source="yfinance",
        date=date(2024, 6, 1), value_or_text=5.0, unit="%",
        description="Revenue Growth (YoY)",
    ))
    pack.append(Evidence(
        id="E8", type="fundamental", source="yfinance",
        date=date(2024, 6, 1), value_or_text=150.0, unit="ratio",
        description="Debt/Equity",
    ))
    pack.append(Evidence(
        id="E9", type="news", source="Reuters",
        date=date(2024, 6, 1), value_or_text="Apple reports record iPhone sales",
        description="Headline: Apple reports record iPhone sales",
    ))
    pack.append(Evidence(
        id="E10", type="news", source="CNBC",
        date=date(2024, 6, 1), value_or_text="Apple Vision Pro demand exceeds expectations",
        description="Headline: Apple Vision Pro demand exceeds expectations",
    ))
    pack.append(Evidence(
        id="E11", type="filing", source="SEC EDGAR",
        date=date(2024, 11, 1), value_or_text="Apple reports $400 billion in annual revenue.",
        description="SEC 10-K excerpt",
    ))
    pack.append(Evidence(
        id="E12", type="fundamental", source="yfinance",
        date=date(2024, 6, 1), value_or_text=3_000_000_000_000.0, unit="USD",
        description="Market Cap",
    ))
    return pack[:n]


def _base_state(**kwargs) -> GraphState:
    defaults = dict(
        ticker="AAPL",
        evidence_pack=_make_rich_evidence(),
        fetch_errors=[],
        trace=[],
    )
    defaults.update(kwargs)
    return GraphState(**defaults)


def _mock_analyst_brief_with_ids() -> AnalystBrief:
    """AnalystBrief where every item cites at least one evidence ID."""
    return AnalystBrief(
        positives=[
            "Revenue of $400B TTM demonstrates scale dominance (E5)",
            "Gross margin of 44% indicates strong pricing power (E6)",
            "P/E of 28.5 reflects market confidence in earnings quality (E4)",
        ],
        risks=[
            "Debt/equity ratio of 150 warrants monitoring (E8)",
            "Revenue growth of 5% YoY is decelerating vs peers (E7)",
            "Stock near 52-week high $199.62 — limited near-term upside (E2)",
        ],
        notable_numbers=[
            "Market cap $3T — largest company by market value (E12)",
            "52-week range $124.17–$199.62 (E2, E3)",
            "Trailing P/E 28.5 — premium valuation (E4)",
        ],
        data_gaps=["No 10-Q data for most recent quarter"],
    )


def _mock_bull_case_with_5_ids() -> Argument:
    """Bull case where claims collectively cite ≥5 distinct evidence IDs."""
    return Argument(
        claims=[
            "Revenue of $400B TTM with 44% gross margins shows exceptional unit economics (E5, E6)",
            "P/E of 28.5 is justified by consistent earnings quality and buyback program (E4)",
            "News flow is positive: record iPhone sales and Vision Pro demand (E9, E10)",
            "Market cap of $3T reflects durable competitive moat — still attractive at scale (E12)",
            "Revenue growth of 5% YoY, while modest, is on a $400B base (E5, E7)",
        ],
        rebuttal=None,
    )


def _mock_bear_case_with_5_ids() -> Argument:
    """Bear case where claims collectively cite ≥5 distinct evidence IDs."""
    return Argument(
        claims=[
            "Stock at $182.52 trades near 52-week high of $199.62 — risk/reward is unfavourable (E1, E2)",
            "Revenue growth of 5% YoY is decelerating — the growth premium in P/E 28.5 is at risk (E4, E7)",
            "Debt/equity of 150 is elevated; rising interest rates increase refinancing risk (E8)",
            "Revenue growth of 5% suggests iPhone saturation in mature markets (E5, E7)",
            "52-week low of $124.17 shows the stock is capable of a 30%+ drawdown (E3)",
        ],
        rebuttal=None,
    )


def _mock_verdict() -> JudgeVerdict:
    return JudgeVerdict(
        verdict="HOLD",
        reasoning=(
            "Apple's exceptional margins and market position are well-documented (E5, E6), "
            "but the current valuation at P/E 28.5 (E4) leaves little room for error given "
            "decelerating revenue growth (E7). The debate is closely balanced; a HOLD is "
            "appropriate until growth reaccelerates or the multiple compresses."
        ),
        bull_points=[
            "Revenue of $400B with 44% gross margins demonstrates pricing power (E5, E6)",
            "News flow supports positive near-term sentiment (E9, E10)",
            "Market cap leadership reflects durable competitive moat (E12)",
        ],
        bear_points=[
            "Revenue growth decelerating at 5% YoY risks P/E multiple compression (E4, E7)",
            "Debt/equity of 150 adds balance-sheet risk in higher-rate environment (E8)",
            "Stock near 52-week high limits near-term upside (E1, E2)",
        ],
        key_risks=[
            "Multiple compression if revenue growth falls below 3% (E7)",
            "Macro headwinds amplified by elevated debt/equity (E8)",
        ],
        sub_scores=SubScores(
            fundamentals=7.0,
            growth=5.0,
            valuation=4.5,
            sentiment=6.5,
            technicals=None,
        ),
    )


# ── 1. Analyst brief cites ≥3 evidence IDs ────────────────────────────────────


class TestAnalystEvidenceCitations:
    """Spec: Analyst brief cites ≥3 evidence IDs."""

    def test_analyst_brief_cites_at_least_3_evidence_ids(self):
        brief = _mock_analyst_brief_with_ids()

        all_texts = brief.positives + brief.risks + brief.notable_numbers
        total_ids = _count_ids(all_texts)

        assert total_ids >= 3, (
            f"Analyst brief has {total_ids} evidence ID citations — expected ≥3. "
            f"Positives: {brief.positives}\nRisks: {brief.risks}\nNumbers: {brief.notable_numbers}"
        )

    def test_analyst_brief_ids_reference_valid_evidence(self):
        """Every cited ID must exist in the evidence pack."""
        brief = _mock_analyst_brief_with_ids()
        pack = _make_rich_evidence()
        valid_ids = {ev.id for ev in pack}

        cited = _all_ids_in(brief.positives + brief.risks + brief.notable_numbers)
        invalid = cited - valid_ids
        assert not invalid, f"Analyst brief cites non-existent IDs: {invalid}"

    def test_run_analyst_produces_schema_valid_brief(self):
        """run_analyst with mocked LLM returns a valid AnalystBrief Pydantic instance."""
        brief = _mock_analyst_brief_with_ids()
        state = _base_state()

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", return_value=(brief, None)):
            result = run_analyst(state)

        # Must be a valid AnalystBrief
        ab = result["analyst_brief"]
        assert isinstance(ab, AnalystBrief)
        # Schema requires lists for all four fields
        assert isinstance(ab.positives, list)
        assert isinstance(ab.risks, list)
        assert isinstance(ab.notable_numbers, list)
        assert isinstance(ab.data_gaps, list)

    def test_analyst_brief_every_item_cites_id(self):
        """Every positives/risks/notable_numbers entry must end with at least one (E##)."""
        brief = _mock_analyst_brief_with_ids()
        all_items = brief.positives + brief.risks + brief.notable_numbers
        for item in all_items:
            assert _ID_RE.search(item), (
                f"Analyst item missing evidence ID citation: {item!r}"
            )

    def test_run_analyst_uses_synthesis_path_when_specialist_briefs_present(self):
        """When FundamentalsBrief + NewsBrief are set, the synthesis prompt is used."""
        fb = FundamentalsBrief(
            positives=["Gross margin 44% (E6)"],
            risks=["Debt/equity 150 (E8)"],
            notable_numbers=["P/E 28.5 (E4)"],
            data_gaps=[],
        )
        nb = NewsBrief(
            recent_developments=["Record iPhone sales (E9)"],
            sentiment_signals=["Positive tone (E10)"],
            filing_highlights=["Annual revenue $400B (E11)"],
            data_gaps=[],
        )
        brief = _mock_analyst_brief_with_ids()
        state = _base_state(fundamentals_brief=fb, news_brief=nb)

        captured: dict[str, str] = {}

        def _mock_call(client, model, system_prompt, user_prompt, response_model, **kw):
            captured["user"] = user_prompt
            return brief, None

        with patch("app.agents.analyst.reasoning_client", MagicMock()), \
             patch("app.agents.analyst.call_structured", side_effect=_mock_call):
            result = run_analyst(state)

        assert "FUNDAMENTALS BRIEF" in captured["user"]
        assert "NEWS BRIEF" in captured["user"]
        assert result["trace"][0].input_summary == "ticker=AAPL, mode=synthesis"


# ── 2. Optimist cites ≥5 evidence IDs ─────────────────────────────────────────


class TestOptimistEvidenceCitations:
    """Spec: Optimist case cites ≥5 evidence IDs."""

    def test_bull_case_cites_at_least_5_evidence_ids(self):
        bull = _mock_bull_case_with_5_ids()
        ids = _all_ids_in(bull.claims)
        assert len(ids) >= 5, (
            f"Bull case cites only {len(ids)} unique IDs — expected ≥5. "
            f"IDs found: {ids}\nClaims: {bull.claims}"
        )

    def test_bull_case_ids_all_exist_in_evidence(self):
        bull = _mock_bull_case_with_5_ids()
        pack = _make_rich_evidence()
        valid = {ev.id for ev in pack}
        cited = _all_ids_in(bull.claims)
        assert cited <= valid, f"Bull case cites non-existent IDs: {cited - valid}"

    def test_run_optimist_first_pass_produces_schema_valid_argument(self):
        """run_optimist first pass returns a valid Argument Pydantic instance."""
        bull = _mock_bull_case_with_5_ids()
        state = _base_state(analyst_brief=_mock_analyst_brief_with_ids())

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(bull, None)):
            result = run_optimist(state)

        arg = result["bull_case"]
        assert isinstance(arg, Argument)
        assert isinstance(arg.claims, list)
        assert len(arg.claims) >= 1
        # First pass: rebuttal must be absent (None)
        assert arg.rebuttal is None

    def test_run_optimist_rebuttal_pass_sets_rebuttal(self):
        """When bear_case is set, the Optimist-Rebuttal pass populates rebuttal."""
        rebuttal = Rebuttal(
            rebuttal="Debt risk overstated — FCF covers obligations comfortably (E5, E8)",
        )
        original_claims = _mock_bull_case_with_5_ids().claims
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=_mock_bull_case_with_5_ids(),
            bear_case=_mock_bear_case_with_5_ids(),
        )

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", return_value=(rebuttal, None)):
            result = run_optimist(state)

        assert result["trace"][0].agent == "Optimist-Rebuttal"
        assert result["bull_case"].claims == original_claims
        assert result["bull_case"].rebuttal == rebuttal.rebuttal
        # Rebuttal must cite at least one evidence ID
        assert _ID_RE.search(result["bull_case"].rebuttal), (
            "Optimist rebuttal does not cite any evidence ID"
        )

    def test_rebuttal_uses_small_evidence_subset_and_rebuttal_schema(self):
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=_mock_bull_case_with_5_ids(),
            bear_case=_mock_bear_case_with_5_ids(),
            evidence_pack=_make_rich_evidence() + [
                Evidence(
                    id="E13", type="fundamental", source="test",
                    date=date(2024, 6, 1), value_or_text=999.0,
                    description="Unreferenced metric",
                )
            ],
        )
        captured = {}

        def _mock_call(client, model, system_prompt, user_prompt, response_model, **kw):
            captured["user_prompt"] = user_prompt
            captured["response_model"] = response_model
            return Rebuttal(rebuttal="The cited margin supports the bull case (E6)"), None

        with patch("app.agents.optimist.reasoning_client", MagicMock()), \
             patch("app.agents.optimist.call_structured", side_effect=_mock_call):
            run_optimist(state)

        assert captured["response_model"] is Rebuttal
        assert "E13" not in captured["user_prompt"]
        assert "Return only the rebuttal field" in captured["user_prompt"]

    def test_every_bull_claim_cites_at_least_one_id(self):
        bull = _mock_bull_case_with_5_ids()
        for i, claim in enumerate(bull.claims, start=1):
            assert _ID_RE.search(claim), (
                f"Optimist claim {i} has no evidence ID citation: {claim!r}"
            )


# ── 3. Skeptic cites ≥5 evidence IDs ──────────────────────────────────────────


class TestSkepticEvidenceCitations:
    """Spec: Skeptic case cites ≥5 evidence IDs."""

    def test_bear_case_cites_at_least_5_evidence_ids(self):
        bear = _mock_bear_case_with_5_ids()
        ids = _all_ids_in(bear.claims)
        assert len(ids) >= 5, (
            f"Bear case cites only {len(ids)} unique IDs — expected ≥5. "
            f"IDs found: {ids}\nClaims: {bear.claims}"
        )

    def test_bear_case_ids_all_exist_in_evidence(self):
        bear = _mock_bear_case_with_5_ids()
        pack = _make_rich_evidence()
        valid = {ev.id for ev in pack}
        cited = _all_ids_in(bear.claims)
        assert cited <= valid, f"Bear case cites non-existent IDs: {cited - valid}"

    def test_run_skeptic_first_pass_produces_schema_valid_argument(self):
        """run_skeptic first pass returns a valid Argument Pydantic instance."""
        bear = _mock_bear_case_with_5_ids()
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=_mock_bull_case_with_5_ids(),  # no rebuttal → first pass
        )

        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(bear, None)):
            result = run_skeptic(state)

        arg = result["bear_case"]
        assert isinstance(arg, Argument)
        assert isinstance(arg.claims, list)
        assert len(arg.claims) >= 1
        # First pass: rebuttal must be absent (None)
        assert arg.rebuttal is None

    def test_run_skeptic_rebuttal_pass_sets_rebuttal(self):
        """When bull_case.rebuttal is set, the Skeptic-Rebuttal pass fires."""
        rebuttal = Rebuttal(
            rebuttal="Growth deceleration is structural, not cyclical — 5% on $400B base is slowing (E5, E7)",
        )
        original_claims = _mock_bear_case_with_5_ids().claims
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=Argument(
                claims=_mock_bull_case_with_5_ids().claims,
                rebuttal="Debt risk manageable given FCF (E5, E8)",  # triggers rebuttal pass
            ),
            bear_case=_mock_bear_case_with_5_ids(),
        )

        with patch("app.agents.skeptic.reasoning_client", MagicMock()), \
             patch("app.agents.skeptic.call_structured", return_value=(rebuttal, None)):
            result = run_skeptic(state)

        assert result["trace"][0].agent == "Skeptic-Rebuttal"
        assert result["bear_case"].rebuttal is not None
        assert result["bear_case"].claims == original_claims
        assert _ID_RE.search(result["bear_case"].rebuttal), (
            "Skeptic rebuttal does not cite any evidence ID"
        )

    def test_every_bear_claim_cites_at_least_one_id(self):
        bear = _mock_bear_case_with_5_ids()
        for i, claim in enumerate(bear.claims, start=1):
            assert _ID_RE.search(claim), (
                f"Skeptic claim {i} has no evidence ID citation: {claim!r}"
            )


# ── 4. Judge verdict: BUY/HOLD/AVOID with reasoning ──────────────────────────


class TestJudgeVerdict:
    """Spec: Judge verdict is BUY, HOLD, or AVOID with non-empty reasoning."""

    def test_verdict_is_buy_hold_or_avoid(self):
        v = _mock_verdict()
        assert v.verdict in {"BUY", "HOLD", "AVOID"}, (
            f"Verdict must be BUY/HOLD/AVOID, got: {v.verdict!r}"
        )

    def test_verdict_has_non_empty_reasoning(self):
        v = _mock_verdict()
        assert v.reasoning.strip(), "Verdict reasoning must not be empty"
        assert len(v.reasoning) >= 10, (
            f"Verdict reasoning too short: {v.reasoning!r}"
        )

    def test_verdict_has_exactly_3_bull_points(self):
        v = _mock_verdict()
        assert len(v.bull_points) == 3, (
            f"Expected exactly 3 bull_points, got {len(v.bull_points)}"
        )

    def test_verdict_has_exactly_3_bear_points(self):
        v = _mock_verdict()
        assert len(v.bear_points) == 3, (
            f"Expected exactly 3 bear_points, got {len(v.bear_points)}"
        )

    def test_verdict_has_1_to_3_key_risks(self):
        v = _mock_verdict()
        assert 1 <= len(v.key_risks) <= 3, (
            f"Expected 1–3 key_risks, got {len(v.key_risks)}"
        )

    def test_sub_scores_are_within_0_to_10(self):
        v = _mock_verdict()
        ss = v.sub_scores
        for name, val in [
            ("fundamentals", ss.fundamentals),
            ("growth", ss.growth),
            ("valuation", ss.valuation),
            ("sentiment", ss.sentiment),
            ("technicals", ss.technicals),
        ]:
            if val is not None:
                assert 0.0 <= val <= 10.0, (
                    f"sub_scores.{name} = {val} is outside [0, 10]"
                )

    def test_run_judge_returns_schema_valid_verdict(self):
        """run_judge with mocked LLM returns a valid JudgeVerdict Pydantic instance."""
        v = _mock_verdict()
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=Argument(
                claims=_mock_bull_case_with_5_ids().claims,
                rebuttal="Debt manageable given FCF (E5, E8)",
            ),
            bear_case=Argument(
                claims=_mock_bear_case_with_5_ids().claims,
                rebuttal="Growth deceleration is structural (E7)",
            ),
        )

        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", return_value=(v, None)):
            result = run_judge(state)

        verdict = result["verdict"]
        assert isinstance(verdict, JudgeVerdict)
        assert verdict.verdict in {"BUY", "HOLD", "AVOID"}
        assert verdict.reasoning.strip()
        assert len(verdict.bull_points) == 3
        assert len(verdict.bear_points) == 3
        assert 1 <= len(verdict.key_risks) <= 3

    def test_judge_prompt_contains_only_cited_evidence(self):
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=_mock_bull_case_with_5_ids(),
            bear_case=_mock_bear_case_with_5_ids(),
            evidence_pack=_make_rich_evidence() + [
                Evidence(
                    id="E13", type="fundamental", source="test",
                    date=date(2024, 6, 1), value_or_text=999.0,
                    description="Unreferenced metric",
                )
            ],
        )
        captured = {}

        def _mock_call(client, model, system_prompt, user_prompt, response_model, **kw):
            captured["system_prompt"] = system_prompt
            captured["user_prompt"] = user_prompt
            return _mock_verdict(), None

        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", side_effect=_mock_call):
            run_judge(state)

        assert "E13" not in captured["user_prompt"]
        assert "E4 Trailing P/E=28.5" in captured["user_prompt"]
        assert "value for its cited evidence ID" in captured["system_prompt"]

    def test_run_judge_records_error_on_llm_failure(self):
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=_mock_bull_case_with_5_ids(),
            bear_case=_mock_bear_case_with_5_ids(),
        )
        with patch("app.agents.judge.reasoning_client", MagicMock()), \
             patch("app.agents.judge.call_structured", return_value=(None, "LLM unavailable")):
            result = run_judge(state)

        assert result.get("verdict") is None
        assert any("LLM unavailable" in e for e in result["fetch_errors"])
        assert result["trace"][0].output_summary.startswith("FAILED")

    def test_run_judge_skips_gracefully_without_api_key(self):
        with patch("app.agents.judge.reasoning_client", None):
            result = run_judge(_base_state())
        assert any("OPENROUTER_API_KEY" in e or "not set" in e
                   for e in result["fetch_errors"])


# ── 5. Pydantic schema validation ─────────────────────────────────────────────


class TestPydanticSchemaValidation:
    """Spec: All outputs validate against Pydantic schemas."""

    def test_analyst_brief_schema(self):
        ab = AnalystBrief(
            positives=["Revenue growth 20% (E1)"],
            risks=["High debt (E2)"],
            notable_numbers=["P/E 28 (E3)"],
            data_gaps=["No filing data"],
        )
        # model_dump() must succeed (Pydantic v2 round-trip)
        d = ab.model_dump()
        ab2 = AnalystBrief.model_validate(d)
        assert ab2 == ab

    def test_argument_schema_first_pass(self):
        """Argument with claims and no rebuttal (first pass)."""
        arg = Argument(
            claims=["Strong revenue growth (E1)", "High margins (E2)"],
            rebuttal=None,
        )
        d = arg.model_dump()
        arg2 = Argument.model_validate(d)
        assert arg2.rebuttal is None
        assert arg2.claims == arg.claims

    def test_argument_schema_rebuttal_pass(self):
        """Argument with rebuttal (second pass)."""
        arg = Argument(
            claims=["Strong revenue growth (E1)"],
            rebuttal="Bears overstate debt risk (E2)",
        )
        d = arg.model_dump()
        arg2 = Argument.model_validate(d)
        assert arg2.rebuttal == "Bears overstate debt risk (E2)"

    def test_judge_verdict_schema(self):
        v = _mock_verdict()
        d = v.model_dump()
        v2 = JudgeVerdict.model_validate(d)
        assert v2.verdict == v.verdict
        assert v2.reasoning == v.reasoning
        assert v2.sub_scores.fundamentals == v.sub_scores.fundamentals

    def test_judge_verdict_literal_constraint(self):
        """Verdict field must be BUY, HOLD, or AVOID — anything else raises."""
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            JudgeVerdict(
                verdict="SELL",  # invalid — not in Literal
                reasoning="Some reasoning",
                bull_points=["p1", "p2", "p3"],
                bear_points=["b1", "b2", "b3"],
                key_risks=["r1"],
                sub_scores=SubScores(),
            )

    def test_sub_scores_all_optional(self):
        """SubScores must accept all None values."""
        ss = SubScores()
        assert ss.fundamentals is None
        assert ss.growth is None
        assert ss.valuation is None
        assert ss.sentiment is None
        assert ss.technicals is None
        d = ss.model_dump()
        ss2 = SubScores.model_validate(d)
        assert ss2 == ss

    def test_evidence_schema_round_trip(self):
        """Evidence must serialise and deserialise without loss."""
        ev = Evidence(
            id="E1", type="fundamental", source="yfinance",
            date=date(2024, 6, 1), value_or_text=28.5, unit="ratio",
            description="Trailing P/E",
        )
        d = ev.model_dump()
        ev2 = Evidence.model_validate(d)
        assert ev2.id == "E1"
        assert ev2.value_or_text == 28.5

    def test_graph_state_schema_round_trip(self):
        """GraphState must serialise and deserialise correctly."""
        state = _base_state(
            analyst_brief=_mock_analyst_brief_with_ids(),
            bull_case=_mock_bull_case_with_5_ids(),
            bear_case=_mock_bear_case_with_5_ids(),
            verdict=_mock_verdict(),
        )
        d = state.model_dump()
        state2 = GraphState.model_validate(d)
        assert state2.ticker == "AAPL"
        assert state2.verdict is not None
        assert state2.verdict.verdict == "HOLD"
        assert len(state2.evidence_pack) == len(state.evidence_pack)


# ── 6. Full end-to-end workflow with mocked LLM ───────────────────────────────


class TestFullDebateWorkflow:
    """
    Spec: Full debate pipeline produces all required outputs.

    Runs the compiled LangGraph debate_graph with every LLM call mocked.
    Verifies the entire state machine flows correctly from Researcher →
    Specialist chain → Analyst → Optimist → Skeptic → Rebuttals →
    CitationValidator → Judge →
    FactCheckGate → Confidence.
    """

    def _make_pipeline_mocks(self):
        """Return all the mock objects needed to run the full pipeline."""
        import pandas as pd

        base = date(2024, 1, 2)
        idx = pd.DatetimeIndex(
            [pd.Timestamp(base + timedelta(days=i)) for i in range(60)]
        )
        mock_hist = pd.DataFrame(
            {
                "Open":   [150.0 + i * 0.1 for i in range(60)],
                "High":   [155.0 + i * 0.1 for i in range(60)],
                "Low":    [148.0 + i * 0.1 for i in range(60)],
                "Close":  [152.0 + i * 0.1 for i in range(60)],
                "Volume": [50_000_000] * 60,
            },
            index=idx,
        )
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = mock_hist
        mock_ticker.info = {
            "trailingPE": 28.5,
            "totalRevenue": 400_000_000_000,
            "grossMargins": 0.44,
            "operatingMargins": 0.30,
            "profitMargins": 0.26,
            "debtToEquity": 150.0,
            "revenueGrowth": 0.05,
            "marketCap": 3_000_000_000_000,
            "sector": "Technology",
            "currency": "USD",
        }

        from types import SimpleNamespace
        mock_feed = SimpleNamespace(entries=[], bozo=False, bozo_exception=None)

        return mock_ticker, mock_feed

    def test_full_pipeline_produces_verdict(self):
        """Full pipeline with mocked LLM must set verdict, confidence, and analyst_brief."""
        from app.graph.workflow import debate_graph
        from types import SimpleNamespace

        mock_ticker, mock_feed = self._make_pipeline_mocks()

        fb = FundamentalsBrief(
            positives=["Revenue 44% gross margin (E6)"],
            risks=["Debt/equity 150 (E8)"],
            notable_numbers=["P/E 28.5 (E4)"],
            data_gaps=[],
        )
        nb = NewsBrief(
            recent_developments=["Record iPhone sales (E9)"],
            sentiment_signals=["Positive tone (E9)"],
            filing_highlights=[],
            data_gaps=["No 10-K filing"],
        )
        sb = SentimentBrief(
            overall_tone="positive",
            key_themes=["Growth momentum (E9)"],
            risk_flags=[],
            data_note="Based on RSS headlines only.",
        )
        brief = _mock_analyst_brief_with_ids()
        bull_first = _mock_bull_case_with_5_ids()
        bear_first = _mock_bear_case_with_5_ids()
        bull_rebuttal = Rebuttal(rebuttal="Debt risk manageable given FCF (E5, E8)")
        bear_rebuttal = Rebuttal(rebuttal="Growth deceleration is structural (E7)")
        verdict = _mock_verdict()

        queue = [
            (fb, None),           # FundamentalsAnalyst
            (nb, None),           # NewsAnalyst
            (sb, None),           # SentimentAnalyst
            (brief, None),        # Analyst merge
            (bull_first, None),   # Optimist first pass
            (bear_first, None),   # Skeptic first pass
            (bull_rebuttal, None),# Optimist-Rebuttal
            (bear_rebuttal, None),# Skeptic-Rebuttal
            (verdict, None),      # Judge
        ]

        from tests._mocks import typed_queue_mock
        mock_cs = typed_queue_mock(queue, (verdict, None))

        with (
            patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker),
            patch("app.tools.news.feedparser.parse", return_value=mock_feed),
            patch("app.agents.researcher.fast_client", None),
            patch("app.agents.chart_reader.fast_client", None),
            patch("app.agents.fundamentals.reasoning_client", MagicMock()),
            patch("app.agents.news_analyst.reasoning_client", MagicMock()),
            patch("app.agents.sentiment.fast_client", MagicMock()),
            patch("app.agents.analyst.reasoning_client", MagicMock()),
            patch("app.agents.optimist.reasoning_client", MagicMock()),
            patch("app.agents.skeptic.reasoning_client", MagicMock()),
            patch("app.agents.judge.reasoning_client", MagicMock()),
            patch("app.agents.fundamentals.call_structured", side_effect=mock_cs),
            patch("app.agents.news_analyst.call_structured", side_effect=mock_cs),
            patch("app.agents.sentiment.call_structured", side_effect=mock_cs),
            patch("app.agents.analyst.call_structured", side_effect=mock_cs),
            patch("app.agents.optimist.call_structured", side_effect=mock_cs),
            patch("app.agents.skeptic.call_structured", side_effect=mock_cs),
            patch("app.agents.judge.call_structured", side_effect=mock_cs),
        ):
            result = debate_graph.invoke(GraphState(ticker="AAPL"))

        final = GraphState(**result) if isinstance(result, dict) else result

        # ── All required outputs must be present ──────────────────────────────
        assert final.analyst_brief is not None, "analyst_brief must be set"
        assert final.bull_case is not None, "bull_case must be set"
        assert final.bear_case is not None, "bear_case must be set"
        assert final.verdict is not None, "verdict must be set"
        assert final.confidence is not None, "confidence must be set"

        # ── Verdict must be valid ─────────────────────────────────────────────
        assert final.verdict.verdict in {"BUY", "HOLD", "AVOID"}
        assert final.verdict.reasoning.strip()

        # ── Confidence score must be in [0, 100] ─────────────────────────────
        assert 0 <= final.confidence.score <= 100

        # ── Specialist agents must have run ───────────────────────────────────
        agent_names = {t.agent for t in final.trace}
        assert "FundamentalsAnalyst" in agent_names
        assert "NewsAnalyst" in agent_names
        assert "SentimentAnalyst" in agent_names
        assert "Analyst" in agent_names
        assert "Optimist" in agent_names
        assert "Skeptic" in agent_names
        assert "Judge" in agent_names
        assert "Confidence" in agent_names

    def test_full_pipeline_analyst_brief_cites_ids(self):
        """After full pipeline runs, analyst_brief must cite ≥3 evidence IDs."""
        from app.graph.workflow import debate_graph

        mock_ticker, mock_feed = self._make_pipeline_mocks()

        fb = FundamentalsBrief(positives=["Strong (E4)"], risks=["Debt (E8)"], notable_numbers=["P/E (E4)"], data_gaps=[])
        nb = NewsBrief(recent_developments=["News (E9)"], sentiment_signals=["Positive (E9)"], filing_highlights=[], data_gaps=[])
        sb = SentimentBrief(overall_tone="positive", key_themes=["Growth (E9)"], risk_flags=[], data_note="RSS only.")
        brief = _mock_analyst_brief_with_ids()
        bull = _mock_bull_case_with_5_ids()
        bear = _mock_bear_case_with_5_ids()
        bull_r = Rebuttal(rebuttal="Manageable debt (E5, E8)")
        bear_r = Rebuttal(rebuttal="Structural deceleration (E7)")
        verdict = _mock_verdict()

        q = [(fb,None),(nb,None),(sb,None),(brief,None),(bull,None),(bear,None),(bull_r,None),(bear_r,None),(verdict,None)]
        from tests._mocks import typed_queue_mock
        mock_cs = typed_queue_mock(q, (verdict, None))

        with (
            patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker),
            patch("app.tools.news.feedparser.parse", return_value=mock_feed),
            patch("app.agents.researcher.fast_client", None),
            patch("app.agents.chart_reader.fast_client", None),
            patch("app.agents.fundamentals.reasoning_client", MagicMock()),
            patch("app.agents.news_analyst.reasoning_client", MagicMock()),
            patch("app.agents.sentiment.fast_client", MagicMock()),
            patch("app.agents.analyst.reasoning_client", MagicMock()),
            patch("app.agents.optimist.reasoning_client", MagicMock()),
            patch("app.agents.skeptic.reasoning_client", MagicMock()),
            patch("app.agents.judge.reasoning_client", MagicMock()),
            patch("app.agents.fundamentals.call_structured", side_effect=mock_cs),
            patch("app.agents.news_analyst.call_structured", side_effect=mock_cs),
            patch("app.agents.sentiment.call_structured", side_effect=mock_cs),
            patch("app.agents.analyst.call_structured", side_effect=mock_cs),
            patch("app.agents.optimist.call_structured", side_effect=mock_cs),
            patch("app.agents.skeptic.call_structured", side_effect=mock_cs),
            patch("app.agents.judge.call_structured", side_effect=mock_cs),
        ):
            result = debate_graph.invoke(GraphState(ticker="AAPL"))

        final = GraphState(**result) if isinstance(result, dict) else result

        ab = final.analyst_brief
        assert ab is not None
        all_items = ab.positives + ab.risks + ab.notable_numbers
        total_ids = _count_ids(all_items)
        assert total_ids >= 3, (
            f"Analyst brief from full pipeline has {total_ids} ID citations — expected ≥3"
        )

    def test_full_pipeline_debate_claims_pass_citation_validation(self):
        """Only evidence-grounded bull/bear claims survive to the Judge."""
        from app.graph.workflow import debate_graph
        from app.verify.fact_check import run_fact_check

        mock_ticker, mock_feed = self._make_pipeline_mocks()

        fb = FundamentalsBrief(positives=["Strong (E4)"], risks=["Debt (E8)"], notable_numbers=["P/E (E4)"], data_gaps=[])
        nb = NewsBrief(recent_developments=["News (E9)"], sentiment_signals=["Positive (E9)"], filing_highlights=[], data_gaps=[])
        sb = SentimentBrief(overall_tone="positive", key_themes=["Growth (E9)"], risk_flags=[], data_note="RSS only.")
        brief = _mock_analyst_brief_with_ids()
        bull = _mock_bull_case_with_5_ids()
        bear = _mock_bear_case_with_5_ids()
        bull_r = Rebuttal(rebuttal="Manageable debt (E5, E8)")
        bear_r = Rebuttal(rebuttal="Structural deceleration (E7)")
        verdict = _mock_verdict()

        q = [(fb,None),(nb,None),(sb,None),(brief,None),(bull,None),(bear,None),(bull_r,None),(bear_r,None),(verdict,None)]
        from tests._mocks import typed_queue_mock
        mock_cs = typed_queue_mock(q, (verdict, None))

        with (
            patch("app.tools.market_data.yf.Ticker", return_value=mock_ticker),
            patch("app.tools.news.feedparser.parse", return_value=mock_feed),
            patch("app.agents.researcher.fast_client", None),
            patch("app.agents.chart_reader.fast_client", None),
            patch("app.agents.fundamentals.reasoning_client", MagicMock()),
            patch("app.agents.news_analyst.reasoning_client", MagicMock()),
            patch("app.agents.sentiment.fast_client", MagicMock()),
            patch("app.agents.analyst.reasoning_client", MagicMock()),
            patch("app.agents.optimist.reasoning_client", MagicMock()),
            patch("app.agents.skeptic.reasoning_client", MagicMock()),
            patch("app.agents.judge.reasoning_client", MagicMock()),
            patch("app.agents.fundamentals.call_structured", side_effect=mock_cs),
            patch("app.agents.news_analyst.call_structured", side_effect=mock_cs),
            patch("app.agents.sentiment.call_structured", side_effect=mock_cs),
            patch("app.agents.analyst.call_structured", side_effect=mock_cs),
            patch("app.agents.optimist.call_structured", side_effect=mock_cs),
            patch("app.agents.skeptic.call_structured", side_effect=mock_cs),
            patch("app.agents.judge.call_structured", side_effect=mock_cs),
        ):
            result = debate_graph.invoke(GraphState(ticker="AAPL"))

        final = GraphState(**result) if isinstance(result, dict) else result

        assert any(entry.agent == "CitationValidator" for entry in final.trace)
        assert not run_fact_check(final, include_verdict=False).failures

    def test_graph_node_names(self):
        """Compiled graph must include all Phase 2 debate nodes."""
        from app.graph.workflow import debate_graph
        nodes = set(debate_graph.nodes)
        for required in [
            "researcher", "analyst", "optimist", "skeptic",
            "optimist_rebuttal", "skeptic_rebuttal", "citation_validator", "judge",
            "fact_check_gate", "confidence",
        ]:
            assert required in nodes, f"Graph missing required node: {required!r}"
