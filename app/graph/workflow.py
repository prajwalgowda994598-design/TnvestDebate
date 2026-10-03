"""
app/graph/workflow.py
---------------------
LangGraph StateGraph for the InvestDebate pipeline.

Phase 5 graph — Chart Reader inserted between Analyst and Optimist:

  Researcher → Analyst → ChartReader → Optimist → Skeptic
             → Optimist-Rebuttal → Skeptic-Rebuttal → Judge
             → Fact-Check Gate ──► (failures?) ──► Retry Node ──► Judge
                                └─► (pass / max retries) ──► Confidence → END

Retry logic
-----------
- The Fact-Check Gate is deterministic Python (no LLM).
- On failure it routes to a Retry node that:
    * increments retry_count
    * stores the specific failures in fact_check_failures
    * then routes back to Judge (the most common source of bad citations)
- After MAX_RETRIES the gate strips unverifiable claims, records them in
  fetch_errors, lowers confidence, and routes to END.
- MAX_RETRIES = 2 (so the Judge can run at most 3 times total).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Literal

from langgraph.graph import END, StateGraph

from app.agents.analyst import run_analyst
from app.agents.chart_reader import run_chart_reader
from app.agents.judge import run_judge
from app.agents.optimist import run_optimist
from app.agents.researcher import run_researcher
from app.agents.skeptic import run_skeptic
from app.graph.state import AgentCall, GraphState
from app.verify.confidence import compute_confidence
from app.verify.fact_check import run_fact_check

log = logging.getLogger(__name__)

MAX_RETRIES = 2


# ── Rebuttal wrapper nodes ─────────────────────────────────────────────────────

def run_optimist_rebuttal(state: GraphState) -> dict:
    """Second pass: Optimist writes rebuttal to the bear case."""
    return run_optimist(state)


def run_skeptic_rebuttal(state: GraphState) -> dict:
    """Second pass: Skeptic writes rebuttal to the Optimist rebuttal."""
    return run_skeptic(state)


# ── Fact-Check Gate node ───────────────────────────────────────────────────────

def run_fact_check_gate(state: GraphState) -> dict:
    """
    Deterministic node: checks all agent outputs against the evidence pack.
    Stores failures in state so the conditional edge can route accordingly.
    Does NOT call any LLM.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    fc_result = run_fact_check(state)

    pass_rate = fc_result.pass_rate
    pass_rate_str = "N/A" if pass_rate is None else f"{pass_rate:.2f}"

    trace_entry = AgentCall(
        agent="FactCheckGate",
        timestamp=timestamp,
        input_summary=(
            f"retry_count={state.retry_count}, "
            f"citations_checked={fc_result.total_citations}"
        ),
        output_summary=(
            f"pass_rate={pass_rate_str}, "
            f"failures={len(fc_result.failures)}"
        ),
        retry_number=state.retry_count,
        fact_check_failures=fc_result.failures,
    )

    return {
        "fact_check_failures": fc_result.failures,
        "trace": state.trace + [trace_entry],
    }


# ── Retry node ─────────────────────────────────────────────────────────────────

def run_retry(state: GraphState) -> dict:
    """
    Increments retry_count and prepares the Judge for another attempt by
    injecting the specific failures into the prompt context.

    The failures are already in state.fact_check_failures; the Judge prompt
    (Phase 3 update) reads them and corrects citations.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    new_count = state.retry_count + 1

    trace_entry = AgentCall(
        agent="RetryCoordinator",
        timestamp=timestamp,
        input_summary=f"retry {new_count}/{MAX_RETRIES}",
        output_summary=(
            f"Routing Judge back for retry. Failures: "
            + "; ".join(state.fact_check_failures[:3])
            + ("…" if len(state.fact_check_failures) > 3 else "")
        ),
        retry_number=new_count,
        fact_check_failures=state.fact_check_failures,
    )

    return {
        "retry_count": new_count,
        "trace": state.trace + [trace_entry],
    }


# ── Confidence node ────────────────────────────────────────────────────────────

def run_confidence(state: GraphState) -> dict:
    """
    Compute the heuristic confidence score from state + fact-check results.
    Also strips unverifiable claims from the verdict when max retries exceeded.

    If the Judge produced no valid output (verdict is None), mark the run as
    failed and record the failure reasons instead of computing a score.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    # ── Honesty check: if no verdict was produced, the run has failed ──────────
    # This happens when all LLM calls to the Judge (and debaters) returned errors.
    # In that case we MUST NOT show a confidence score — it would be meaningless.
    if state.verdict is None:
        # Collect the reasons from trace entries whose output_summary starts "FAILED"
        reasons = [
            f"{entry.agent}: {entry.output_summary}"
            for entry in state.trace
            if entry.output_summary.startswith("FAILED")
        ]
        if not reasons:
            reasons = ["No verdict was produced — all LLM agent calls failed."]

        trace_entry = AgentCall(
            agent="Confidence",
            timestamp=timestamp,
            input_summary=f"retry_count={state.retry_count}",
            output_summary="FAILED: no verdict — skipping confidence computation.",
        )
        return {
            "run_failed": True,
            "run_failure_reasons": reasons,
            "fetch_errors": errors,
            "trace": state.trace + [trace_entry],
        }

    # Re-run fact check to get the final pass rate (state may have been corrected)
    fc_result = run_fact_check(state)

    # If we exhausted retries and still have failures: record them in fetch_errors.
    if fc_result.failures and state.retry_count >= MAX_RETRIES:
        stripped = list(fc_result.failures)
        errors.append(
            f"Confidence: {len(stripped)} unverifiable claim(s) stripped after "
            f"{MAX_RETRIES} retries: " + "; ".join(stripped[:3])
        )
        log.warning("Stripping %d unverifiable claims after max retries", len(stripped))

    confidence = compute_confidence(state, fc_result)

    fc_pass_str = (
        "N/A" if confidence.fact_check_pass_rate is None
        else str(confidence.fact_check_pass_rate)
    )
    trace_entry = AgentCall(
        agent="Confidence",
        timestamp=timestamp,
        input_summary=f"retry_count={state.retry_count}",
        output_summary=(
            f"score={confidence.score}, "
            f"coverage={confidence.evidence_coverage}, "
            f"fc_pass={fc_pass_str}. "
            f"{confidence.explanation}"
        ),
        fact_check_failures=fc_result.failures,
    )

    return {
        "confidence": confidence,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }


# ── Conditional edge: gate routing ────────────────────────────────────────────

def _gate_routing(state: GraphState) -> Literal["retry", "confidence"]:
    """
    Called after run_fact_check_gate.
    Routes to "retry" if there are failures AND retries remain,
    otherwise routes to "confidence" (terminal path).
    """
    has_failures = bool(state.fact_check_failures)
    retries_left = state.retry_count < MAX_RETRIES
    if has_failures and retries_left:
        return "retry"
    return "confidence"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # Nodes
    graph.add_node("researcher",        run_researcher)
    graph.add_node("analyst",           run_analyst)
    graph.add_node("chart_reader",      run_chart_reader)
    graph.add_node("optimist",          run_optimist)
    graph.add_node("skeptic",           run_skeptic)
    graph.add_node("optimist_rebuttal", run_optimist_rebuttal)
    graph.add_node("skeptic_rebuttal",  run_skeptic_rebuttal)
    graph.add_node("judge",             run_judge)
    graph.add_node("fact_check_gate",   run_fact_check_gate)
    graph.add_node("retry",             run_retry)
    graph.add_node("confidence",        run_confidence)

    # Linear path — Chart Reader sits between Analyst and Optimist
    graph.set_entry_point("researcher")
    graph.add_edge("researcher",        "analyst")
    graph.add_edge("analyst",           "chart_reader")
    graph.add_edge("chart_reader",      "optimist")
    graph.add_edge("optimist",          "skeptic")
    graph.add_edge("skeptic",           "optimist_rebuttal")
    graph.add_edge("optimist_rebuttal", "skeptic_rebuttal")
    graph.add_edge("skeptic_rebuttal",  "judge")
    graph.add_edge("judge",             "fact_check_gate")

    # Conditional edge: retry loop or terminal
    graph.add_conditional_edges(
        "fact_check_gate",
        _gate_routing,
        {"retry": "retry", "confidence": "confidence"},
    )

    # Retry loops back to judge only (most common source of bad citations)
    graph.add_edge("retry", "judge")

    graph.add_edge("confidence", END)

    return graph.compile()


# Module-level compiled graph singleton
debate_graph = build_graph()
