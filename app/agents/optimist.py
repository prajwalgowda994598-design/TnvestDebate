"""
app/agents/optimist.py
----------------------
Optimist agent: builds the strongest honest bull case, then (on second pass)
writes a targeted rebuttal to the Skeptic's bear case.

Pass control is determined by whether state.bear_case is populated:
  - bear_case is None  → first pass: produce bull claims
  - bear_case is set   → second pass: produce rebuttal only
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from app.graph.state import AgentCall, Argument, GraphState, Rebuttal
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an equity research analyst making the bull case for an Indian stock (NSE/BSE).
Your job is to build the strongest HONEST argument for investing.

Rules:
- Every claim MUST end with an evidence ID citation: (E1) or (E3, E7).
- Only cite IDs from the evidence list provided. Do not invent numbers.
- A numeric claim must match the value for its cited evidence ID. If it does
  not match, omit the number or make the claim qualitative.
- Cite the evidence ID that actually supports each value; do not reuse an ID
  for a different metric.
- "Honest" means: acknowledge real risks exist but argue they are manageable.
- Aim for 4-6 specific, number-backed claims.
- Do NOT produce a rebuttal field on the first pass — leave it null.
- Express monetary values in ₹ (rupees) using lakh/crore conventions:
  1 lakh = ₹1,00,000; 1 crore = ₹1,00,00,000.
  Example: "Market Cap: ₹12.5 lakh cr" or "Revenue: ₹85,000 cr".
"""

REBUTTAL_SYSTEM_PROMPT = """\
You are an equity research analyst defending the bull case for a stock.
The Skeptic has made a bear case. Write a focused rebuttal.

Rules:
- Attack the Skeptic's WEAKEST or most overstated claims specifically.
- Every counter-point MUST end with an evidence ID citation: (E1) or (E3, E7).
- Only cite IDs from the evidence list provided. Do not invent numbers.
- Do not introduce numeric claims unless the cited evidence has that exact value.
- Do not repeat or rewrite the existing claims. Return only a rebuttal of 1-3 sentences.
"""


def _evidence_text(
    state: GraphState,
    cited_ids: set[str] | None = None,
) -> str:
    lines = []
    for ev in state.evidence_pack:
        if cited_ids is not None and ev.id not in cited_ids:
            continue
        val = ev.value_or_text
        if isinstance(val, str) and len(val) > 200:
            val = val[:200] + "…"
        unit = f" {ev.unit}" if ev.unit else ""
        lines.append(f"{ev.id} [{ev.type}] {ev.description}: {val}{unit}")
    return "\n".join(lines) or "No cited evidence available; do not add numeric claims."


def run_optimist(state: GraphState) -> dict:
    """LangGraph node function — handles both first pass and rebuttal pass."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)
    is_rebuttal = state.bear_case is not None and state.bull_case is not None

    if reasoning_client is None:
        err = "Optimist skipped: OPENROUTER_API_KEY not set"
        errors.append(err)
        trace_entry = AgentCall(
            agent="Optimist" if not is_rebuttal else "Optimist-Rebuttal",
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}",
            output_summary=err,
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    brief = state.analyst_brief

    if not is_rebuttal:
        # ── First pass: build bull case ───────────────────────────────────────
        evidence_text = _evidence_text(state)
        user_prompt = (
            f"Ticker: {state.ticker}\n\n"
            f"Analyst brief summary:\n"
            f"Positives: {brief.positives if brief else 'N/A'}\n"
            f"Risks: {brief.risks if brief else 'N/A'}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            "Build the bull case. Produce a list of claims only. "
            "Set rebuttal to null."
        )
        system = SYSTEM_PROMPT
        agent_name = "Optimist"
    else:
        # ── Second pass: write rebuttal ───────────────────────────────────────
        bear_claims = "\n".join(
            f"- {c}" for c in (state.bear_case.claims if state.bear_case else [])
        )
        prior_claims = state.bull_case.claims if state.bull_case else []
        cited_ids = {
            eid
            for text in [*prior_claims, *state.bear_case.claims]
            for eid in re.findall(r"\bE\d+\b", text)
        }
        evidence_text = _evidence_text(state, cited_ids)
        user_prompt = (
            f"Ticker: {state.ticker}\n\n"
            f"Your bull case claims:\n"
            + "\n".join(f"- {c}" for c in prior_claims)
            + f"\n\nSkeptic's bear case:\n{bear_claims}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            "Write a focused rebuttal to the bear case. Return only the rebuttal "
            "field; do not rewrite the claims."
        )
        system = REBUTTAL_SYSTEM_PROMPT
        agent_name = "Optimist-Rebuttal"

    response_model = Rebuttal if is_rebuttal else Argument
    response, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=system,
        user_prompt=user_prompt,
        response_model=response_model,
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

    if is_rebuttal:
        argument = state.bull_case.model_copy(update={"rebuttal": response.rebuttal})
    else:
        argument = response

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
        "bull_case": argument,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }
