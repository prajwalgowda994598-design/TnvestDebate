"""
app/agents/analyst.py
---------------------
Analyst agent: reads the Evidence Pack and produces a structured brief.

Every line in the brief must cite at least one evidence ID (e.g. "(E3, E7)").
The LLM is given the full evidence pack as a numbered list so it can only
reference IDs that actually exist — the prompt enforces this explicitly.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from app.graph.state import AgentCall, AnalystBrief, GraphState
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a senior equity research analyst. You will receive a numbered list of
evidence items (id, type, description, value) collected about a publicly traded
company. Your job is to produce a concise analytical brief.

Rules:
- Every item in positives, risks, and notable_numbers MUST end with one or more
  evidence ID citations in the format (E1) or (E3, E7).
- Only cite IDs that appear in the evidence list provided to you.
- data_gaps lists things that are MISSING from the evidence (no citations needed).
- Be specific: quote actual numbers from the evidence rather than vague statements.
- If data is thin, say so in data_gaps and be conservative in positives.
"""


def _format_evidence(state: GraphState) -> str:
    """Render the evidence pack as a compact numbered list for the prompt."""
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
    """LangGraph node function."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if reasoning_client is None:
        err = "Analyst skipped: OPENROUTER_API_KEY not set"
        log.warning(err)
        errors.append(err)
        trace_entry = AgentCall(
            agent="Analyst",
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}",
            output_summary=err,
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    evidence_text = _format_evidence(state)
    user_prompt = (
        f"Company ticker: {state.ticker}\n\n"
        f"Evidence pack ({len(state.evidence_pack)} items):\n{evidence_text}\n\n"
        "Produce the analyst brief. Include 3-5 positives, 3-5 risks, "
        "3-5 notable numbers, and list any important data gaps."
    )

    brief, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=AnalystBrief,
    )

    if err_msg:
        errors.append(f"Analyst LLM call failed: {err_msg}")
        log.warning("Analyst failed: %s", err_msg)
        trace_entry = AgentCall(
            agent="Analyst",
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}, evidence={len(state.evidence_pack)} items",
            output_summary=f"FAILED: {err_msg}",
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    trace_entry = AgentCall(
        agent="Analyst",
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}, evidence={len(state.evidence_pack)} items",
        output_summary=(
            f"positives={len(brief.positives)}, risks={len(brief.risks)}, "
            f"notable_numbers={len(brief.notable_numbers)}, gaps={len(brief.data_gaps)}"
        ),
    )
    log.info("Analyst: %s", trace_entry.output_summary)

    return {
        "analyst_brief": brief,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }
