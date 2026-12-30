"""
app/debate_replay.py
--------------------
Structure a finished run's debate for replay in the UI.

Pure function over the stored GraphState: no network, no LLM.

The graph is fixed, so the debate always has the same shape:
    Round 1  Optimist claims   vs  Skeptic claims
    Round 2  Optimist rebuttal vs  Skeptic rebuttal
    Judge    verdict, reasoning, the points it kept, key risks

What is NOT here, because the app does not record it: per-argument confidence,
"who won a round", or any text beyond what the agents stored. Timestamps come
from the trace and show when each agent pass ran.

Every cited evidence ID is checked against the run's evidence pack so a
citation to an ID that does not exist is visible instead of silently trusted.
"""

from __future__ import annotations

import re
from typing import Optional

from app.graph.state import AgentCall, Evidence, GraphState

_CITE = re.compile(r"\bE\d+\b")


def _citations(text: str, by_id: dict[str, Evidence]) -> list[dict]:
    out, seen = [], set()
    for eid in _CITE.findall(text or ""):
        if eid in seen:
            continue
        seen.add(eid)
        ev = by_id.get(eid)
        out.append({
            "id": eid,
            "found": ev is not None,
            "description": ev.description if ev else None,
        })
    return out


def _item(text: str, by_id: dict[str, Evidence]) -> dict:
    return {"text": text, "citations": _citations(text, by_id)}


def _entry(trace: list[AgentCall], agent: str, *, ok_only: bool = False) -> Optional[AgentCall]:
    for e in reversed(trace):
        if e.agent == agent and not (ok_only and e.output_summary.startswith("FAILED")):
            return e
    return None


def _side(
    agent: str,
    trace_agent: str,
    texts: list[str],
    state: GraphState,
    by_id: dict[str, Evidence],
    notes: list[str],
    what: str,
) -> Optional[dict]:
    entry = _entry(state.trace, trace_agent)
    if not texts:
        reason = entry.output_summary[:200] if entry else "no trace entry"
        notes.append(f"{agent} {what} missing: {reason}")
        return None
    return {
        "agent": agent,
        "timestamp": entry.timestamp if entry else None,
        "items": [_item(t, by_id) for t in texts],
    }


def build_replay(state: GraphState) -> dict:
    by_id = {ev.id: ev for ev in state.evidence_pack}
    notes: list[str] = []
    bull, bear = state.bull_case, state.bear_case

    r1_bull = _side("Optimist", "Optimist", bull.claims if bull else [], state, by_id, notes, "claims")
    r1_bear = _side("Skeptic", "Skeptic", bear.claims if bear else [], state, by_id, notes, "claims")
    r2_bull = _side("Optimist", "Optimist-Rebuttal", [bull.rebuttal] if bull and bull.rebuttal else [],
                    state, by_id, notes, "rebuttal")
    r2_bear = _side("Skeptic", "Skeptic-Rebuttal", [bear.rebuttal] if bear and bear.rebuttal else [],
                    state, by_id, notes, "rebuttal")

    rounds = []
    if r1_bull or r1_bear:
        rounds.append({"round": 1, "title": "Opening claims", "bull": r1_bull, "bear": r1_bear})
    if r2_bull or r2_bear:
        rounds.append({"round": 2, "title": "Rebuttals", "bull": r2_bull, "bear": r2_bear})

    judge = None
    v = state.verdict
    if v is not None:
        j_entry = _entry(state.trace, "Judge", ok_only=True)
        judge = {
            "verdict": v.verdict,
            "reasoning": _item(v.reasoning, by_id),
            "bull_points": [_item(t, by_id) for t in v.bull_points],
            "bear_points": [_item(t, by_id) for t in v.bear_points],
            "key_risks": [_item(t, by_id) for t in v.key_risks],
            "sub_scores": v.sub_scores.model_dump(),
            "confidence": state.confidence.score if state.confidence else None,
            "timestamp": j_entry.timestamp if j_entry else None,
        }
    else:
        notes.append("The Judge produced no verdict for this run.")

    if state.retry_count:
        notes.append(f"The Judge was re-run {state.retry_count} time(s) after fact-check failures; "
                     "the verdict shown is the last one.")
    if state.run_failed:
        notes.append("This run is marked failed; any verdict shown is a fallback, not a normal result.")

    return {
        "run_id": state.run_id,
        "ticker": state.ticker,
        "run_failed": state.run_failed,
        "run_failure_reasons": state.run_failure_reasons,
        "rounds": rounds,
        "judge": judge,
        "notes": notes,
        "limits": "A replay of the saved output of each agent pass, not a live conversation. "
                  "The app stores no per-argument confidence, so no round is scored.",
    }
