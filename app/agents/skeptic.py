"""
app/agents/skeptic.py
---------------------
Skeptic agent: builds the strongest honest bear case, then (on second pass)
writes a targeted rebuttal to the Optimist's rebuttal.

Pass control mirrors optimist.py:
  - bull_case.rebuttal is None  → first pass: produce bear claims
  - bull_case.rebuttal is set   → second pass: produce skeptic rebuttal
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.graph.state import AgentCall, Argument, GraphState
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an equity research analyst making the bear case for a stock.
Your job is to build the strongest HONEST argument against investing.

Rules:
- Every claim MUST end with an evidence ID citation: (E1) or (E3, E7).
- Only cite IDs from the evidence list provided. Do not invent numbers.
- Attack the Optimist's WEAKEST claims specifically.
- "Honest" means: do not manufacture risks not supported by evidence.
- Aim for 4-6 specific, number-backed claims.
- Do NOT produce a rebuttal field on the first pass — leave it null.
"""

REBUTTAL_SYSTEM_PROMPT = """\
You are an equity research analyst defending the bear case for a stock.
The Optimist has written a rebuttal to your bear case. Respond to it.

Rules:
- Focus on the weakest points in the Optimist's rebuttal.
- Every counter-point MUST end with an evidence ID citation: (E1) or (E3, E7).
- Only cite IDs from the evidence list provided. Do not invent numbers.
- Keep the rebuttal to 3-5 sentences.
"""


def _evidence_text(state: GraphState) -> str:
    lines = []
    for ev in state.evidence_pack:
        val = ev.value_or_text
        if isinstance(val, str) and len(val) > 200:
            val = val[:200] + "…"
        unit = f" {ev.unit}" if ev.unit else ""
        lines.append(f"{ev.id} [{ev.type}] {ev.description}: {val}{unit}")
    return "\n".join(lines)


def run_skeptic(state: GraphState) -> dict:
    """LangGraph node function — handles both first pass and rebuttal pass."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    # Second pass when the Optimist has already written its rebuttal
    is_rebuttal = (
        state.bull_case is not None and state.bull_case.rebuttal is not None
    )

    if reasoning_client is None:
        err = "Skeptic skipped: OPENROUTER_API_KEY not set"
        errors.append(err)
        trace_entry = AgentCall(
            agent="Skeptic" if not is_rebuttal else "Skeptic-Rebuttal",
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}",
            output_summary=err,
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    evidence_text = _evidence_text(state)
    brief = state.analyst_brief

    if not is_rebuttal:
        # ── First pass: build bear case ───────────────────────────────────────
        bull_claims = "\n".join(
            f"- {c}" for c in (state.bull_case.claims if state.bull_case else [])
        )
        user_prompt = (
            f"Ticker: {state.ticker}\n\n"
            f"Analyst brief risks: {brief.risks if brief else 'N/A'}\n\n"
            f"Optimist's bull case:\n{bull_claims}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            "Build the bear case. Attack the Optimist's weakest claims. "
            "Produce a list of claims only. Set rebuttal to null."
        )
        system = SYSTEM_PROMPT
        agent_name = "Skeptic"
    else:
        # ── Second pass: write rebuttal ───────────────────────────────────────
        optimist_rebuttal = (
            state.bull_case.rebuttal if state.bull_case else "N/A"
        )
        bear_claims = "\n".join(
            f"- {c}" for c in (state.bear_case.claims if state.bear_case else [])
        )
        user_prompt = (
            f"Ticker: {state.ticker}\n\n"
            f"Your bear case claims:\n{bear_claims}\n\n"
            f"Optimist's rebuttal:\n{optimist_rebuttal}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            "Write a rebuttal defending the bear case. "
            "Return the SAME claims list as before, plus fill in the rebuttal field."
        )
        system = REBUTTAL_SYSTEM_PROMPT
        agent_name = "Skeptic-Rebuttal"

    argument, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=system,
        user_prompt=user_prompt,
        response_model=Argument,
        step_name=agent_name,
    )

    if err_msg:
        errors.append(f"{agent_name} LLM call failed: {err_msg}")
        trace_entry = AgentCall(
            agent=agent_name,
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}",
            output_summary=f"FAILED: {err_msg}",
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    trace_entry = AgentCall(
        agent=agent_name,
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}",
        output_summary=(
            f"claims={len(argument.claims)}, "
            f"rebuttal={'yes' if argument.rebuttal else 'none'}"
        ),
    )
    log.info("%s: %s", agent_name, trace_entry.output_summary)

    return {
        "bear_case": argument,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }
