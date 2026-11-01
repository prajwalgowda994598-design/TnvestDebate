"""
app/agents/news_analyst.py
--------------------------
NewsAnalyst agent — Phase 1 split of analyst.py.

Reads only news and filing evidence from the Evidence Pack and produces
a NewsBrief covering:
  - recent developments (significant events in the news)
  - sentiment signals (overall tone / direction of coverage)
  - filing highlights (key points from 10-K/10-Q if available)

Every item MUST cite at least one evidence ID.
If no filing data is available, filing_highlights is an empty list and
that absence is noted in data_gaps — it is never invented.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.graph.state import AgentCall, GraphState, NewsBrief
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a financial news and filings analyst. You receive a list of news
headlines and SEC/BSE filing excerpts for a publicly traded company.

Your job: produce a structured brief focused on recent developments,
news sentiment signals, and key points from any filing excerpts.

Rules:
- Every item in recent_developments, sentiment_signals, and filing_highlights
  MUST end with one or more evidence ID citations: (E1) or (E3, E7).
- Only cite IDs from the evidence list provided. Do NOT invent stories.
- If filing_highlights is empty because no filing data was provided, leave it
  as an empty list and note this in data_gaps.
- data_gaps lists MISSING information (no citations needed).
- Focus ONLY on news and filings — ignore price and financial ratios.
- Do NOT infer long-term trends from a handful of headlines.
"""


def _filter_evidence(state: GraphState) -> str:
    """Render only news and filing evidence items."""
    lines = []
    for ev in state.evidence_pack:
        if ev.type not in ("news", "filing"):
            continue
        val = ev.value_or_text
        if isinstance(val, str) and len(val) > 300:
            val = val[:300] + "…"
        unit = f" {ev.unit}" if ev.unit else ""
        lines.append(
            f"{ev.id} [{ev.type}] {ev.description}: {val}{unit} (date: {ev.date})"
        )
    return "\n".join(lines) if lines else "(no news or filing evidence available)"


def run_news_analyst(state: GraphState) -> dict:
    """LangGraph node function."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if reasoning_client is None:
        err = "NewsAnalyst skipped: no LLM API key configured"
        log.warning(err)
        errors.append(err)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="NewsAnalyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}",
                output_summary=err,
            )],
        }

    evidence_text = _filter_evidence(state)
    n_news    = sum(1 for ev in state.evidence_pack if ev.type == "news")
    n_filing  = sum(1 for ev in state.evidence_pack if ev.type == "filing")
    
    # Track reachable sources
    reachable = list(set(ev.type for ev in state.evidence_pack if ev.type in ("news", "filing")))

    user_prompt = (
        f"Company ticker: {state.ticker}\n\n"
        f"News and filing evidence ({n_news} headlines, {n_filing} filing excerpts):\n"
        f"{evidence_text}\n\n"
        "Produce the news brief. Include 2–4 recent developments, 2–3 sentiment "
        "signals, filing highlights (or empty list if none), and any data gaps."
    )

    brief, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=NewsBrief,
        step_name="NewsAnalyst",
    )

    if err_msg:
        errors.append(f"NewsAnalyst LLM call failed: {err_msg}")
        log.warning("NewsAnalyst failed: %s", err_msg)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="NewsAnalyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}, news={n_news}, filings={n_filing}",
                output_summary=f"FAILED: {err_msg}",
            )],
        }

    trace_entry = AgentCall(
        agent="NewsAnalyst",
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}, news={n_news}, filings={n_filing}",
        output_summary=(
            f"developments={len(brief.recent_developments)}, "
            f"signals={len(brief.sentiment_signals)}, "
            f"filings={len(brief.filing_highlights)}, "
            f"gaps={len(brief.data_gaps)}"
        ),
    )
    log.info("NewsAnalyst: %s", trace_entry.output_summary)

    return {
        "news_brief": brief,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
        "reachable_sources": {**state.reachable_sources, "NewsAnalyst": reachable},
    }
