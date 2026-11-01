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
- bull_points and bear_points must each contain exactly 3 items.
- key_risks must contain 1–3 items.
- reasoning must be 2–4 sentences.
- Do NOT invent evidence. Only reference claims that appeared in the debate.
"""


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

    bull_claims = "\n".join(f"- {c}" for c in (bull.claims if bull else []))
    bull_rebuttal = bull.rebuttal if bull else "N/A"
    bear_claims = "\n".join(f"- {c}" for c in (bear.claims if bear else []))
    bear_rebuttal = bear.rebuttal if bear else "N/A"
    brief = state.analyst_brief
    technicals = state.technicals or "Technical analysis not available — omit technicals sub-score (set to null)."

    # If this is a retry, inject the specific fact-check failures so the
    # Judge knows exactly which citations to fix.
    retry_note = ""
    if state.retry_count > 0 and state.fact_check_failures:
        failures_text = "\n".join(f"  - {f}" for f in state.fact_check_failures)
        retry_note = (
            f"\n\n⚠ RETRY {state.retry_count}: The previous verdict failed "
            f"fact-checking. Fix these specific issues before responding:\n"
            f"{failures_text}\n"
            "Only cite evidence IDs that exist. Numbers must match evidence values."
        )

    user_prompt = (
        f"Ticker: {state.ticker}\n\n"
        f"Analyst data gaps: {brief.data_gaps if brief else []}\n\n"
        f"--- TECHNICAL SUMMARY ---\n{technicals}\n\n"
        f"--- BULL CASE ---\n{bull_claims}\n\n"
        f"Optimist rebuttal to bear: {bull_rebuttal}\n\n"
        f"--- BEAR CASE ---\n{bear_claims}\n\n"
        f"Skeptic rebuttal to bull: {bear_rebuttal}\n\n"
        f"Deliver the verdict. Remember: prefer HOLD under uncertainty. "
        f"Provide exactly 3 bull_points, 3 bear_points, 1-3 key_risks."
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
