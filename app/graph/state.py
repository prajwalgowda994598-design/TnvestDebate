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


class AnalystBrief(BaseModel):
    """
    Output of the Analyst agent.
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


class SubScores(BaseModel):
    """
    Component scores (0–10) used by the Judge and surfaced in the UI.
    technicals stays 0.0 until Phase 5 (Chart Reader) is built.
    """

    fundamentals: float = 0.0
    growth: float = 0.0
    valuation: float = 0.0
    sentiment: float = 0.0
    technicals: float = 0.0  # populated in Phase 5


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
    signal_agreement: float  # alignment across fundamentals/news/technicals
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
    analyst_brief: Optional[AnalystBrief] = None
    technicals: Optional[str] = None  # plain text summary until Phase 5
    bull_case: Optional[Argument] = None
    bear_case: Optional[Argument] = None
    verdict: Optional[JudgeVerdict] = None
    confidence: Optional[ConfidenceBreakdown] = None

    # retry / control flow
    retry_count: int = 0
    fact_check_failures: list[str] = Field(default_factory=list)

    # run-level failure flag — set when the Judge produced no valid output
    # (e.g. all LLM calls failed).  When True, verdict and confidence must
    # NOT be shown; the UI shows failure_reasons instead.
    run_failed: bool = False
    run_failure_reasons: list[str] = Field(default_factory=list)

    # audit trail
    trace: list[AgentCall] = Field(default_factory=list)
    fetch_errors: list[str] = Field(default_factory=list)
    # ^ graceful-degrade log: records what could NOT be fetched
