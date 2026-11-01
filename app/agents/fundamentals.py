"""
app/agents/fundamentals.py
--------------------------
FundamentalsAnalyst agent — Phase 1 split of analyst.py.

Reads only price and fundamental evidence from the Evidence Pack and
produces a FundamentalsBrief covering:
  - valuation ratios (P/E, P/B, EV/EBITDA)
  - growth metrics (revenue growth, earnings growth)
  - profitability (gross/operating/net margins, FCF)
  - balance-sheet health (debt/equity, current ratio)
  - 52-week price context

Every item in the brief MUST cite at least one evidence ID.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.graph.state import AgentCall, FundamentalsBrief, GraphState
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a fundamental equity analyst covering Indian stocks (NSE/BSE). You receive a list of price and
financial data evidence items for a publicly traded company.

Your job: produce a structured brief focused on valuation, growth,
profitability, and balance-sheet health.

Rules:
- Every item in positives, risks, and notable_numbers MUST end with one or
  more evidence ID citations in the format (E1) or (E3, E7).
- Only cite IDs from the evidence list provided. Do NOT invent numbers.
- data_gaps lists things MISSING from the evidence (no citations needed).
- Be specific: quote actual numbers (P/E, margin %, growth %) from evidence.
- If data is thin, be conservative and list gaps honestly.
- Focus ONLY on fundamentals — ignore news and sentiment.
- Express monetary values in ₹ (rupees) using lakh/crore conventions:
  1 lakh = ₹1,00,000; 1 crore = ₹1,00,00,000.
  Example: "Market Cap: ₹12.5 lakh cr" or "Revenue: ₹85,000 cr".
"""


def _filter_evidence(state: GraphState) -> str:
    """Render only price and fundamental evidence items."""
    lines = []
    for ev in state.evidence_pack:
        if ev.type not in ("price", "fundamental"):
            continue
        val = ev.value_or_text
        if isinstance(val, str) and len(val) > 200:
            val = val[:200] + "…"
        unit = f" {ev.unit}" if ev.unit else ""
        lines.append(
            f"{ev.id} [{ev.type}] {ev.description}: {val}{unit} (date: {ev.date})"
        )
    return "\n".join(lines) if lines else "(no price/fundamental evidence available)"


def run_fundamentals_analyst(state: GraphState) -> dict:
    """LangGraph node function."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if reasoning_client is None:
        err = "FundamentalsAnalyst skipped: no LLM API key configured"
        log.warning(err)
        errors.append(err)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="FundamentalsAnalyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}",
                output_summary=err,
            )],
        }

    evidence_text = _filter_evidence(state)
    n_items = sum(1 for ev in state.evidence_pack if ev.type in ("price", "fundamental"))
    
    # Track reachable sources
    reachable = list(set(ev.type for ev in state.evidence_pack if ev.type in ("price", "fundamental")))

    user_prompt = (
        f"Company ticker: {state.ticker}\n\n"
        f"Price and fundamental evidence ({n_items} items):\n{evidence_text}\n\n"
        "Produce the fundamentals brief. Include 3–5 positives, 3–5 risks, "
        "3–5 notable numbers (P/E, margins, growth rates), and list any gaps."
    )

    brief, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=FundamentalsBrief,
        step_name="FundamentalsAnalyst",
    )

    if err_msg:
        errors.append(f"FundamentalsAnalyst LLM call failed: {err_msg}")
        log.warning("FundamentalsAnalyst failed: %s", err_msg)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="FundamentalsAnalyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}, evidence={n_items} items",
                output_summary=f"FAILED: {err_msg}",
            )],
        }

    trace_entry = AgentCall(
        agent="FundamentalsAnalyst",
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}, evidence={n_items} items",
        output_summary=(
            f"positives={len(brief.positives)}, risks={len(brief.risks)}, "
            f"notable={len(brief.notable_numbers)}, gaps={len(brief.data_gaps)}"
        ),
    )
    log.info("FundamentalsAnalyst: %s", trace_entry.output_summary)

    return {
        "fundamentals_brief": brief,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
        "reachable_sources": {**state.reachable_sources, "FundamentalsAnalyst": reachable},
    }
