"""
app/graph/workflow.py
---------------------
LangGraph StateGraph for the InvestDebate pipeline.

Phase 1 graph — fan-out analyst team:

  Researcher
    → FundamentalsAnalyst  ─┐
    → NewsAnalyst          ─┤ (sequential — LangGraph is sync)
    → SentimentAnalyst     ─┤
    → ChartReader          ─┘
    → Analyst (merge)
    → Optimist → Skeptic
    → Optimist-Rebuttal → Skeptic-Rebuttal
    → Judge
    → Fact-Check Gate ──► (failures?) ──► Retry Node ──► Judge
                       └─► (pass / max retries) ──► Confidence → END

Fan-out design
--------------
LangGraph's StateGraph is synchronous.  True parallelism requires an async
graph (LangGraph 0.2+) with async node functions, which adds significant
complexity for free-tier LLMs that benefit from the rate limiter anyway.
For now the four specialist nodes run sequentially (still faster than a
single monolithic analyst since each is more focused).

Failed branches are recorded in trace and fetch_errors but do NOT abort the
pipeline.  The Analyst merge node synthesises whatever is available.

Retry logic
-----------
Same as before: FactCheckGate → RetryCoordinator → Judge (max MAX_RETRIES).
After max retries, confidence is computed with a penalty.
If verdict is None (all LLM calls failed), run_failed is set True.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Literal

from langgraph.graph import END, StateGraph

from app.agents.analyst import run_analyst
from app.agents.chart_reader import run_chart_reader
from app.agents.fundamentals import run_fundamentals_analyst
from app.agents.judge import run_judge
from app.agents.news_analyst import run_news_analyst
from app.agents.optimist import run_optimist
from app.agents.researcher import run_researcher
from app.agents.sentiment import run_sentiment_analyst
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
    """Increments retry_count and prepares the Judge for another attempt."""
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
    Compute heuristic confidence or mark run as failed if no verdict exists.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if state.verdict is None:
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

    fc_result = run_fact_check(state)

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
    has_failures = bool(state.fact_check_failures)
    retries_left = state.retry_count < MAX_RETRIES
    if has_failures and retries_left:
        return "retry"
    return "confidence"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # Researcher
    graph.add_node("researcher",            run_researcher)

    # Fan-out: four specialist nodes (sequential — all write different state keys)
    graph.add_node("fundamentals_analyst",  run_fundamentals_analyst)
    graph.add_node("news_analyst",          run_news_analyst)
    graph.add_node("sentiment_analyst",     run_sentiment_analyst)
    graph.add_node("chart_reader",          run_chart_reader)

    # Merge: synthesise specialist briefs into AnalystBrief
    graph.add_node("analyst",              run_analyst)

    # Debate
    graph.add_node("optimist",             run_optimist)
    graph.add_node("skeptic",              run_skeptic)
    graph.add_node("optimist_rebuttal",    run_optimist_rebuttal)
    graph.add_node("skeptic_rebuttal",     run_skeptic_rebuttal)
    graph.add_node("judge",                run_judge)

    # Verification
    graph.add_node("fact_check_gate",      run_fact_check_gate)
    graph.add_node("retry",                run_retry)
    graph.add_node("confidence",           run_confidence)

    # ── Edges ──────────────────────────────────────────────────────────────────

    # Researcher → fan-out (sequential chain)
    graph.set_entry_point("researcher")
    graph.add_edge("researcher",           "fundamentals_analyst")
    graph.add_edge("fundamentals_analyst", "news_analyst")
    graph.add_edge("news_analyst",         "sentiment_analyst")
    graph.add_edge("sentiment_analyst",    "chart_reader")

    # Fan-out → merge
    graph.add_edge("chart_reader",         "analyst")

    # Debate pipeline
    graph.add_edge("analyst",              "optimist")
    graph.add_edge("optimist",             "skeptic")
    graph.add_edge("skeptic",              "optimist_rebuttal")
    graph.add_edge("optimist_rebuttal",    "skeptic_rebuttal")
    graph.add_edge("skeptic_rebuttal",     "judge")
    graph.add_edge("judge",                "fact_check_gate")

    # Conditional: retry loop or terminal
    graph.add_conditional_edges(
        "fact_check_gate",
        _gate_routing,
        {"retry": "retry", "confidence": "confidence"},
    )
    graph.add_edge("retry",                "judge")
    graph.add_edge("confidence",           END)

    return graph.compile()


# Module-level compiled graph singleton
debate_graph = build_graph()
