"""
app/agents/judge.py
-------------------
Judge agent: reads both cases + rebuttals and delivers the final verdict.

Outputs JudgeVerdict with:
  - verdict: BUY / HOLD / AVOID
  - reasoning: paragraph explanation
  - bull_points: top 3 from the Optimist
  - bear_points: top 3 from the Skeptic
  - key_risks: up to 3 risks to monitor
  - sub_scores: SubScores (fundamentals, growth, valuation, sentiment, technicals)

If evidence is thin or the debate is balanced, the correct output is HOLD
with low sub-scores — the Judge is explicitly prompted to prefer HOLD under
uncertainty rather than forcing a strong verdict.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from app.graph.state import AgentCall, GraphState, JudgeVerdict
from app.llm import REASONING_MODEL, call_structured, reasoning_client

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a senior investment committee judge. You have read both the bull and
bear cases for a stock, including their rebuttals. Your job is to deliver a
fair, evidence-grounded verdict.

Verdict options:
  BUY   — the bull case is materially stronger; risk/reward favours investing
  HOLD  — the cases are balanced, evidence is thin, or uncertainty is high
  AVOID — the bear case is materially stronger; risk/reward does not favour investing

Rules:
- Default to HOLD when in doubt. A HOLD with honest reasoning is better than
  a forced BUY or AVOID.
- Sub-scores are 0–10. Score 5 for average/neutral, higher for clear positives,
  lower for clear negatives. OMIT (set to null/None) any sub-score dimension
  for which you have NO underlying data — do not assign 0 just because data
  is missing. Specifically:
    * fundamentals, growth, valuation: omit if no price or fundamental evidence.
    * sentiment: omit if no news evidence.
    * technicals: omit if no technical summary is available; set to 5.0 only if
      the summary explicitly says neutral.
- Include up to 3 bull_points and bear_points, using only validated claims.
- If a side has no validated claims, return an empty list for that side.
- Never invent replacement claims to meet a requested list length.
- key_risks must contain 1–3 items.
- reasoning must be 2–4 sentences.
- Only use claims and evidence shown in the prompt. Any numeric value must match
  the value for its cited evidence ID; otherwise omit the number.
- Keep each point concise. Do not restate the full debate.
"""


def _compact(text: str, limit: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def run_judge(state: GraphState) -> dict:
    """LangGraph node function."""
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if reasoning_client is None:
        err = "Judge skipped: OPENROUTER_API_KEY not set"
        errors.append(err)
        trace_entry = AgentCall(
            agent="Judge",
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}",
            output_summary=err,
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    bull = state.bull_case
    bear = state.bear_case

    bull_claims = "\n".join(
        f"- {_compact(c, 240)}" for c in (bull.claims if bull else [])
    ) or "- No bull claims available."
    bull_rebuttal = _compact(bull.rebuttal, 320) if bull and bull.rebuttal else "N/A"
    bear_claims = "\n".join(
        f"- {_compact(c, 240)}" for c in (bear.claims if bear else [])
    ) or "- No bear claims available."
    bear_rebuttal = _compact(bear.rebuttal, 320) if bear and bear.rebuttal else "N/A"
    brief = state.analyst_brief
    technicals = _compact(state.technicals, 500) if state.technicals else (
        "Unavailable; omit technicals sub-score."
    )
    cited_ids = {
        eid
        for text in [
            *(bull.claims if bull else []),
            bull_rebuttal,
            *(bear.claims if bear else []),
            bear_rebuttal,
        ]
        for eid in re.findall(r"\bE\d+\b", text)
    }
    evidence_by_id = {ev.id: ev for ev in state.evidence_pack}
    evidence_lines = []
    for evidence_id in sorted(cited_ids, key=lambda value: int(value[1:])):
        ev = evidence_by_id.get(evidence_id)
        if ev is None:
            continue
        value = _compact(str(ev.value_or_text), 100)
        unit = f" {ev.unit}" if ev.unit else ""
        evidence_lines.append(f"{ev.id} {ev.description}={value}{unit}")
    evidence_text = "\n".join(evidence_lines) or "No cited evidence available."

    # If this is a retry, inject the specific fact-check failures so the
    # Judge knows exactly which citations to fix.
    retry_note = ""
    judge_failures = [
        failure for failure in state.fact_check_failures
        if failure.startswith("Judge ")
    ]
    if state.retry_count > 0 and judge_failures:
        failures_text = "\n".join(f"  - {f}" for f in judge_failures)
        retry_note = (
            f"\n\n⚠ RETRY {state.retry_count}: The previous verdict failed "
            f"fact-checking. Fix these specific issues before responding:\n"
            f"{failures_text}\n"
            "Only cite evidence IDs that exist. Numbers must match evidence values."
        )

    user_prompt = (
        f"Ticker: {state.ticker}\n"
        f"Data gaps: {', '.join(_compact(gap, 100) for gap in (brief.data_gaps[:3] if brief else [])) or 'None reported'}\n"
        f"Technical summary: {technicals}\n"
        f"Evidence (ID, metric=value):\n{evidence_text}\n"
        f"Bull claims:\n{bull_claims}\n"
        f"Bull rebuttal: {bull_rebuttal}\n"
        f"Bear claims:\n{bear_claims}\n"
        f"Bear rebuttal: {bear_rebuttal}\n"
        "Choose BUY, HOLD, or AVOID. Prefer HOLD under uncertainty, especially "
        "if either side has no validated claims. Do not invent claims to fill "
        "the lists. Return up to 3 points per side and 1-3 key_risks."
        f"{retry_note}"
    )

    verdict, err_msg = call_structured(
        client=reasoning_client,
        model=REASONING_MODEL,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=JudgeVerdict,
        step_name="Judge",
    )

    if err_msg:
        errors.append(f"Judge LLM call failed: {err_msg}")
        trace_entry = AgentCall(
            agent="Judge",
            timestamp=timestamp,
            input_summary=f"ticker={state.ticker}",
            output_summary=f"FAILED: {err_msg}",
        )
        return {"fetch_errors": errors, "trace": state.trace + [trace_entry]}

    trace_entry = AgentCall(
        agent="Judge",
        timestamp=timestamp,
        input_summary=f"ticker={state.ticker}",
        output_summary=(
            f"verdict={verdict.verdict}, "
            f"fundamentals={verdict.sub_scores.fundamentals}, "
            f"growth={verdict.sub_scores.growth}, "
            f"valuation={verdict.sub_scores.valuation}"
        ),
    )
    log.info("Judge: %s", trace_entry.output_summary)

    return {
        "verdict": verdict,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }
