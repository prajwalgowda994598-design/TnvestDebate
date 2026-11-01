"""
app/agents/analyst.py
---------------------
Analyst merge node — Phase 1 refactor.

This node runs AFTER the fan-out (FundamentalsAnalyst, NewsAnalyst,
SentimentAnalyst, ChartReader) and synthesises their outputs into a
single AnalystBrief that the Optimist, Skeptic, and Judge consume.

Design
------
- If all three specialist briefs are available, ask the LLM to synthesise them.
- If only some briefs are available (a fan-out branch failed), synthesise what
  is available and note the gaps.
- If no briefs are available (all branches failed), fall back to the legacy
  behaviour: read the full evidence pack and produce the best brief possible.
- A failed merge is recorded in fetch_errors but does NOT abort the pipeline;
  Optimist/Skeptic/Judge will still run with whatever state is available.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.graph.state import AgentCall, AnalystBrief, GraphState
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a senior equity research analyst synthesising three specialist briefs
into a single unified brief for an investment debate.

Rules:
- Every item in positives, risks, and notable_numbers MUST end with one or
  more evidence ID citations in the format (E1) or (E3, E7).
- Only cite IDs that actually appear in the specialist briefs provided.
- data_gaps should aggregate gaps reported by all three specialists.
- Be concise: aim for 4–6 positives, 4–6 risks, 4–6 notable numbers.
- If a specialist brief is missing (branch failed), note that in data_gaps.
"""

_FALLBACK_SYSTEM_PROMPT = """\
You are a senior equity research analyst. You will receive a numbered list of
evidence items collected about a publicly traded company. Produce a concise
analytical brief.

Rules:
- Every item in positives, risks, and notable_numbers MUST end with one or more
  evidence ID citations in the format (E1) or (E3, E7).
- Only cite IDs that appear in the evidence list.
- data_gaps lists things MISSING from the evidence (no citations needed).
- Be specific: quote actual numbers from the evidence.
"""


def _format_evidence(state: GraphState) -> str:
    lines = []
    for ev in state.evidence_pack:
        val = ev.value_or_text
        if isinstance(val, str) and len(val) > 200:
            val = val[:200] + "…"
        unit = f" {ev.unit}" if ev.unit else ""
        lines.append(
            f"{ev.id} [{ev.type}] {ev.description}: {val}{unit} (date: {ev.date})"
        )
    return "\n".join(lines)


def run_analyst(state: GraphState) -> dict:
    """LangGraph node function — merge node for Phase 1 fan-out."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if reasoning_client is None:
        err = "Analyst skipped: no LLM API key configured"
        log.warning(err)
        errors.append(err)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="Analyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}",
                output_summary=err,
            )],
        }

    fb = state.fundamentals_brief
    nb = state.news_brief
    sb = state.sentiment_brief

    have_specialists = any(x is not None for x in (fb, nb, sb))

    if have_specialists:
        # ── Synthesis path: at least one specialist brief is available ─────────
        parts = [f"Ticker: {state.ticker}\n"]

        if fb:
            parts.append(
                f"=== FUNDAMENTALS BRIEF ===\n"
                f"Positives: {fb.positives}\n"
                f"Risks: {fb.risks}\n"
                f"Notable numbers: {fb.notable_numbers}\n"
                f"Gaps: {fb.data_gaps}\n"
            )
        else:
            parts.append("=== FUNDAMENTALS BRIEF === (failed — not available)\n")

        if nb:
            parts.append(
                f"=== NEWS BRIEF ===\n"
                f"Recent developments: {nb.recent_developments}\n"
                f"Sentiment signals: {nb.sentiment_signals}\n"
                f"Filing highlights: {nb.filing_highlights}\n"
                f"Gaps: {nb.data_gaps}\n"
            )
        else:
            parts.append("=== NEWS BRIEF === (failed — not available)\n")

        if sb:
            parts.append(
                f"=== SENTIMENT BRIEF ===\n"
                f"Overall tone: {sb.overall_tone}\n"
                f"Key themes: {sb.key_themes}\n"
                f"Risk flags: {sb.risk_flags}\n"
                f"Note: {sb.data_note}\n"
            )
        else:
            parts.append("=== SENTIMENT BRIEF === (failed — not available)\n")

        parts.append(
            "\nSynthesise the above into a unified AnalystBrief. "
            "Include 4–6 positives, 4–6 risks, 4–6 notable numbers, and data gaps."
        )

        user_prompt = "\n".join(parts)
        system = SYSTEM_PROMPT
        mode = "synthesis"

    else:
        # ── Fallback path: all branches failed — read raw evidence ────────────
        evidence_text = _format_evidence(state)
        user_prompt = (
            f"Company ticker: {state.ticker}\n\n"
            f"Evidence pack ({len(state.evidence_pack)} items):\n{evidence_text}\n\n"
            "Produce the analyst brief. Include 3–5 positives, 3–5 risks, "
            "3–5 notable numbers, and list important data gaps."
        )
        system = _FALLBACK_SYSTEM_PROMPT
        mode = "fallback"

    brief, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=system,
        user_prompt=user_prompt,
        response_model=AnalystBrief,
        step_name="Analyst",
    )

    if err_msg:
        errors.append(f"Analyst merge failed: {err_msg}")
        log.warning("Analyst merge failed: %s", err_msg)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="Analyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}, mode={mode}",
                output_summary=f"FAILED: {err_msg}",
            )],
        }

    trace_entry = AgentCall(
        agent="Analyst",
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}, mode={mode}",
        output_summary=(
            f"positives={len(brief.positives)}, risks={len(brief.risks)}, "
            f"notable={len(brief.notable_numbers)}, gaps={len(brief.data_gaps)}"
        ),
    )
    log.info("Analyst: %s", trace_entry.output_summary)

    return {
        "analyst_brief": brief,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }
