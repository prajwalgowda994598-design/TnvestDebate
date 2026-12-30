"""
app/graph/state.py
------------------
All Pydantic v2 models that flow through the LangGraph graph.
Every agent reads from and writes to GraphState.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

# ── Evidence atom ──────────────────────────────────────────────────────────────

EvidenceType = Literal["price", "fundamental", "news", "filing", "technical"]


class Evidence(BaseModel):
    """
    A single fact collected by the Researcher.

    All downstream agents may only cite facts by referencing an Evidence `id`
    (e.g. "E1", "E12").  This is the core anti-hallucination mechanism: the
    Fact-Check Gate will verify that every cited ID exists and that quoted
    numbers match `value_or_text` within a small tolerance.
    """

    id: str
    # "E1", "E2", … — unique within one run, assigned by the Researcher
    type: EvidenceType
    source: str
    # e.g. "yfinance", "SEC EDGAR", "Reuters RSS"
    date: date
    # the date the data refers to (not the fetch date)
    value_or_text: Any
    # float for price / fundamental / technical, str for news / filing
    unit: Optional[str] = None
    # "USD", "%", "ratio" — omitted for text evidence
    description: str = ""
    # human-readable label: "Trailing P/E", "Revenue FY2023", …


# ── Agent outputs ──────────────────────────────────────────────────────────────


class AgentCall(BaseModel):
    """One entry in the trace log; persisted so the UI can replay the debate."""

    agent: str
    timestamp: str  # ISO-8601
    input_summary: str
    output_summary: str
    retry_number: int = 0
    fact_check_failures: list[str] = Field(default_factory=list)


class FundamentalsBrief(BaseModel):
    """
    Output of the FundamentalsAnalyst agent (Phase 1 split).
    Covers price history, valuation ratios, margins, balance-sheet metrics.
    Every cited item must end with an evidence ID: (E1) or (E3, E7).
    """

    positives: list[str]        # fundamental positives with evidence IDs
    risks: list[str]            # fundamental risks with evidence IDs
    notable_numbers: list[str]  # key metrics with evidence IDs
    data_gaps: list[str]        # missing fundamental data (no citations needed)


class NewsBrief(BaseModel):
    """
    Output of the NewsAnalyst agent (Phase 1 split).
    Covers recent headlines and SEC/BSE filing excerpts.
    Every cited item must end with an evidence ID.
    """

    recent_developments: list[str]  # significant recent events with IDs
    sentiment_signals: list[str]    # tone / direction of news flow with IDs
    filing_highlights: list[str]    # key points from filings; empty if no filing data
    data_gaps: list[str]            # e.g. "No filing data for this ticker"


class SentimentBrief(BaseModel):
    """
    Output of the SentimentAnalyst agent (Phase 1 split).
    Derived ONLY from headlines and news evidence already in the Evidence Pack —
    no invented social-media data.  States explicitly when social data is absent.
    """

    overall_tone: str               # "positive" | "negative" | "mixed" | "neutral"
    key_themes: list[str]           # recurring themes in the news with IDs
    risk_flags: list[str]           # negative signals that deserve attention with IDs
    data_note: str                  # honest note about available sources
    # e.g. "Based on 8 RSS headlines only. No social-media data available."


class AnalystBrief(BaseModel):
    """
    Merged output consumed by Optimist / Skeptic / Judge.
    Synthesises FundamentalsBrief + NewsBrief + SentimentBrief.
    Every string in positives / risks / notable_numbers must end with
    one or more evidence ID citations, e.g. "(E3, E7)".
    """

    positives: list[str]
    risks: list[str]
    notable_numbers: list[str]
    data_gaps: list[str]


class Argument(BaseModel):
    """
    Bull or bear case from the Optimist / Skeptic.
    Each claim string must end with an evidence ID citation "(E##)".
    rebuttal is filled in on the second pass through each agent.
    """

    claims: list[str]
    rebuttal: Optional[str] = None


class Rebuttal(BaseModel):
    """A focused rebuttal returned without regenerating the agent's claims."""

    rebuttal: str


class SubScores(BaseModel):
    """
    Component scores (0–10) used by the Judge and surfaced in the UI.

    Each field defaults to None.  The Judge sets scores only for dimensions
    it has real evidence for.  None is rendered as "N/A" in the UI.

    The sentinel 5.0 is still accepted (LLMs may return it for "neutral") but
    the UI and confidence scorer treat 5.0 the same as a "no opinion" default
    when the corresponding evidence type is absent from the evidence pack.
    """

    fundamentals: Optional[float] = None
    growth: Optional[float] = None
    valuation: Optional[float] = None
    sentiment: Optional[float] = None
    technicals: Optional[float] = None


class JudgeVerdict(BaseModel):
    verdict: Literal["BUY", "HOLD", "AVOID"]
    reasoning: str
    bull_points: list[str]  # top 3 strongest from the Optimist
    bear_points: list[str]  # top 3 strongest from the Skeptic
    key_risks: list[str]
    sub_scores: SubScores


class ConfidenceBreakdown(BaseModel):
    """
    Heuristic 0-100 score computed in code (verify/confidence.py).
    NOT a calibrated probability — see README for limitations.
    """

    score: int  # 0-100
    evidence_coverage: float  # fraction of expected data categories fetched
    data_recency_score: float  # 0-1, falls off for stale data
    fact_check_pass_rate: Optional[float]  # None when zero citations checked (N/A)
    argument_gap: float  # how decisively Judge scored one side (0-1)
    signal_agreement: Optional[float]  # None when <2 real-data signals (N/A)
    explanation: str  # one sentence: "pulled up by X, pulled down by Y"


# ── Top-level graph state ──────────────────────────────────────────────────────


class GraphState(BaseModel):
    """
    The single object that flows through every node of the LangGraph graph.
    Agents read what they need and return a partial dict that LangGraph merges.
    """

    # inputs
    ticker: str
    run_id: str = Field(default_factory=lambda: str(uuid4()))

    # pipeline outputs (all Optional; filled in as the graph runs)
    evidence_pack: list[Evidence] = Field(default_factory=list)
    # Phase 1 specialist briefs (fan-out)
    fundamentals_brief: Optional[FundamentalsBrief] = None
    news_brief: Optional[NewsBrief] = None
    sentiment_brief: Optional[SentimentBrief] = None
    # Merged brief (consumed by Optimist/Skeptic/Judge)
    analyst_brief: Optional[AnalystBrief] = None
    technicals: Optional[str] = None           # plain text summary from ChartReader
    indicators_snapshot: dict = Field(default_factory=dict)
    # ^ structured indicator values from ChartReader: sma_50, rsi_14, signal, etc.
    sparkline_prices: list[float] = Field(default_factory=list)
    # ^ last ≤50 daily closes for the frontend SVG sparkline
    bull_case: Optional[Argument] = None
    bear_case: Optional[Argument] = None
    verdict: Optional[JudgeVerdict] = None
    confidence: Optional[ConfidenceBreakdown] = None

    # retry / control flow
    retry_count: int = 0
    fact_check_failures: list[str] = Field(default_factory=list)
    # Pre-Judge citation checks remain in the final confidence calculation.
    citation_validation_failures: list[str] = Field(default_factory=list)
    citation_validation_total: int = 0
    citation_validation_passed: int = 0

    # run-level failure flag — set when the Judge produced no valid output
    # (e.g. all LLM calls failed).  When True, verdict and confidence must
    # NOT be shown; the UI shows failure_reasons instead.
    run_failed: bool = False
    run_failure_reasons: list[str] = Field(default_factory=list)

    # audit trail
    trace: list[AgentCall] = Field(default_factory=list)
    fetch_errors: list[str] = Field(default_factory=list)
    # ^ graceful-degrade log: records what could NOT be fetched
    # Track which agents failed (for partial-debate banner & confidence penalty)
    failed_agents: list[str] = Field(default_factory=list)

    # Track data source reachability per analyst agent
    # Key = agent name, Value = list of data source types that were reachable
    reachable_sources: dict[str, list[str]] = Field(default_factory=dict)
