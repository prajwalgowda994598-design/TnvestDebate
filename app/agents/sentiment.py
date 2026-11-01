"""
app/agents/sentiment.py
-----------------------
SentimentAnalyst agent — Phase 1 addition.

Derives market sentiment from the news and filing evidence ALREADY fetched
by the Researcher.  It never invents social-media sources or external data.

What it uses:
  - News evidence items (type="news") — RSS headlines
  - Filing evidence items (type="filing") — management tone in filings

What it explicitly does NOT use:
  - Reddit / Twitter / any social data (not fetched)
  - Analyst ratings (not in our Evidence Pack)

The SentimentBrief includes a `data_note` field that is always populated
with an honest description of what sources were actually available.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.graph.state import AgentCall, GraphState, SentimentBrief
from app.llm import FAST_MODEL, call_structured, fast_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a market sentiment analyst. You receive news headlines and, where
available, excerpts from company filings.

Your job: assess the prevailing market sentiment toward this company based
ONLY on the evidence provided. Do not infer sentiment from price data or
financial ratios.

Rules:
- overall_tone must be one of: "positive", "negative", "mixed", "neutral".
- Every item in key_themes and risk_flags MUST end with an evidence ID: (E1).
- Only cite evidence IDs from the list provided.
- data_note MUST accurately describe the sources you actually have.
  Examples:
    "Based on 8 RSS headlines. No social-media or analyst-rating data available."
    "Based on 12 RSS headlines and 2 filing excerpts. No social-media data."
    "No news or filing data available; sentiment assessment not possible."
- If you have NO news evidence, set overall_tone to "neutral", leave
  key_themes and risk_flags empty, and explain in data_note.
- Never invent sentiment signals not present in the evidence.
"""


def _filter_evidence(state: GraphState) -> tuple[str, int, int]:
    """Return (formatted text, n_news, n_filing) for news+filing evidence only."""
    lines = []
    n_news = n_filing = 0
    for ev in state.evidence_pack:
        if ev.type == "news":
            n_news += 1
        elif ev.type == "filing":
            n_filing += 1
        else:
            continue
        val = ev.value_or_text
        if isinstance(val, str) and len(val) > 250:
            val = val[:250] + "…"
        lines.append(
            f"{ev.id} [{ev.type}] {ev.description}: {val} (date: {ev.date})"
        )
    text = "\n".join(lines) if lines else "(no news or filing evidence available)"
    return text, n_news, n_filing


def run_sentiment_analyst(state: GraphState) -> dict:
    """LangGraph node function."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if fast_client is None:
        err = "SentimentAnalyst skipped: no LLM API key configured"
        log.warning(err)
        errors.append(err)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="SentimentAnalyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}",
                output_summary=err,
            )],
        }

    evidence_text, n_news, n_filing = _filter_evidence(state)
    
    # Track reachable sources
    reachable = list(set(ev.type for ev in state.evidence_pack if ev.type in ("news", "filing")))

    # Build an honest source description for the prompt
    if n_news == 0 and n_filing == 0:
        source_note = "No news or filing data is available."
    elif n_filing == 0:
        source_note = (
            f"You have {n_news} RSS headline(s). "
            "No filing excerpts or social-media data are available."
        )
    else:
        source_note = (
            f"You have {n_news} RSS headline(s) and {n_filing} filing excerpt(s). "
            "No social-media data is available."
        )

    user_prompt = (
        f"Company ticker: {state.ticker}\n\n"
        f"Available evidence:\n{evidence_text}\n\n"
        f"Source context: {source_note}\n\n"
        "Produce the sentiment brief. If there is no usable evidence, "
        "set overall_tone to 'neutral', leave themes/flags empty, "
        "and explain in data_note."
    )

    brief, err_msg = call_structured(
        client=fast_client,
        model=FAST_MODEL,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=SentimentBrief,
        step_name="SentimentAnalyst",
    )

    if err_msg:
        errors.append(f"SentimentAnalyst LLM call failed: {err_msg}")
        log.warning("SentimentAnalyst failed: %s", err_msg)
        return {
            "fetch_errors": errors,
            "trace": state.trace + [AgentCall(
                agent="SentimentAnalyst", timestamp=timestamp,
                input_summary=f"ticker={state.ticker}, news={n_news}, filings={n_filing}",
                output_summary=f"FAILED: {err_msg}",
            )],
        }

    trace_entry = AgentCall(
        agent="SentimentAnalyst",
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}, news={n_news}, filings={n_filing}",
        output_summary=(
            f"tone={brief.overall_tone}, "
            f"themes={len(brief.key_themes)}, "
            f"flags={len(brief.risk_flags)}"
        ),
    )
    log.info("SentimentAnalyst: %s", trace_entry.output_summary)

    return {
        "sentiment_brief": brief,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
        "reachable_sources": {**state.reachable_sources, "SentimentAnalyst": reachable},
    }
