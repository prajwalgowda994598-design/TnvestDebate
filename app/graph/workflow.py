"""
app/graph/workflow.py
---------------------
LangGraph StateGraph for the InvestDebate pipeline.

Phase 1 graph — sequential specialist analyst chain:

  Researcher
    → FundamentalsAnalyst   (price + fundamental evidence)
    → NewsAnalyst           (news + filing evidence)
    → SentimentAnalyst      (headlines only; honest about missing social data)
    → ChartReader           (pure-Python indicators + optional LLM interpretation)
    → Analyst (merge)       (synthesises all four briefs into one AnalystBrief)
    → Optimist → Skeptic
    → Optimist-Rebuttal → Skeptic-Rebuttal
    → Judge
    → Fact-Check Gate ──► (failures?) ──► Retry Node ──► Judge
                       └─► (pass / max retries) ──► Confidence → END

Sequential design
-----------------
The four specialist nodes run one after another in a straight LangGraph edge
chain.  LangGraph's StateGraph is synchronous — true node parallelism would
require the async graph API (LangGraph 0.2+) and significantly more complexity.
Sequential execution is correct and simpler; each specialist node is also faster
than the old monolithic Analyst because it focuses on a smaller slice of evidence.

Failed specialist branches are recorded in trace and fetch_errors but do NOT
abort the pipeline.  The Analyst merge node synthesises whatever is available,
falling back to raw evidence if all specialist branches failed.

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
    import time
    t0 = time.perf_counter()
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

    elapsed = time.perf_counter() - t0
    print(f"[timing] Retry {new_count}/{MAX_RETRIES}: {elapsed:.1f}s")

    return {
        "retry_count": new_count,
        "trace": state.trace + [trace_entry],
    }


# ── Confidence node ────────────────────────────────────────────────────────────

def run_confidence(state: GraphState) -> dict:
    """
    Compute heuristic confidence or mark run as failed if no verdict exists.

    When the Judge failed (usually 429 rate-limit) but the Optimist/Skeptic
    produced real debate content, synthesise a minimal HOLD verdict so the
    UI can display the debate rather than a blank "ANALYZING" card.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    errors = list(state.fetch_errors)

    if state.verdict is None:
        # Collect all failure reasons for the banner
        reasons = [
            f"{entry.agent}: {entry.output_summary}"
            for entry in state.trace
            if entry.output_summary.startswith("FAILED")
        ]
        if not reasons:
            reasons = ["No verdict was produced — all LLM agent calls failed."]

        # ── Partial-verdict fallback ───────────────────────────────────────
        # If we have debate content (Optimist claims exist), synthesise a
        # minimal HOLD verdict so the debate is not silently discarded.
        # This is clearly labelled "HOLD — insufficient data" and carries
        # a very low confidence score.
        from app.graph.state import JudgeVerdict, SubScores

        has_bull = bool(state.bull_case and state.bull_case.claims)
        has_bear = bool(state.bear_case and state.bear_case.claims)

        if has_bull or has_bear:
            bull_pts = list(state.bull_case.claims[:3]) if has_bull else []
            bear_pts = list(state.bear_case.claims[:3]) if has_bear else []
            fallback_verdict = JudgeVerdict(
                verdict="HOLD",
                reasoning=(
                    "⚠ The Judge LLM was rate-limited and could not deliver a verdict. "
                    "Debate arguments were collected but no independent verdict was rendered. "
                    "This HOLD is a fallback, not a real recommendation."
                ),
                bull_points=bull_pts,
                bear_points=bear_pts,
                key_risks=["LLM rate limit prevented a definitive verdict.",
                           "Rerun when API quota resets for a real analysis."],
                sub_scores=SubScores(),
            )
            # Still mark run_failed so the UI shows the warning banner
            trace_entry = AgentCall(
                agent="Confidence",
                timestamp=timestamp,
                input_summary=f"retry_count={state.retry_count}",
                output_summary=(
                    "PARTIAL: Judge rate-limited — emitting fallback HOLD verdict. "
                    "Confidence=0."
                ),
            )
            return {
                "verdict":             fallback_verdict,
                "run_failed":          True,
                "run_failure_reasons": reasons,
                "fetch_errors":        errors,
                "trace":               state.trace + [trace_entry],
            }

        # No debate content at all — genuine total failure
        trace_entry = AgentCall(
            agent="Confidence",
            timestamp=timestamp,
            input_summary=f"retry_count={state.retry_count}",
            output_summary="FAILED: no verdict — skipping confidence computation.",
        )
        return {
            "run_failed":          True,
            "run_failure_reasons": reasons,
            "fetch_errors":        errors,
            "trace":               state.trace + [trace_entry],
        }

    fc_result = run_fact_check(state)

    if fc_result.failures and state.retry_count >= MAX_RETRIES:
        stripped = list(fc_result.failures)
        errors.append(
            f"Confidence: {len(stripped)} unverifiable claim(s) stripped after "
            f"{MAX_RETRIES} retries: " + "; ".join(stripped[:3])
        )
        log.warning("Stripping %d unverifiable claims after max retries", len(stripped))

    # Collect agents that failed during this run
    failed_agents = [
        entry.agent for entry in state.trace
        if entry.output_summary.startswith("FAILED")
    ]

    confidence = compute_confidence(state, fc_result, failed_agents)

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
        "failed_agents": failed_agents,
        "fetch_errors": errors,
        "trace": state.trace + [trace_entry],
    }


# ── Conditional edge: gate routing ────────────────────────────────────────────

def _gate_routing(state: GraphState) -> Literal["retry", "confidence"]:
    has_failures  = bool(state.fact_check_failures)
    retries_left  = state.retry_count < MAX_RETRIES

    # Do NOT retry if the Judge produced no verdict — this means the LLM is
    # down (rate-limited / 429).  Retrying just wastes more API calls.
    judge_failed = state.verdict is None

    if has_failures and retries_left and not judge_failed:
        return "retry"
    return "confidence"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # Researcher
    graph.add_node("researcher",            run_researcher)

    # Specialist chain: four nodes run sequentially, each writing a different state key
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

    # Researcher → specialist chain (sequential)
    graph.set_entry_point("researcher")
    graph.add_edge("researcher",           "fundamentals_analyst")
    graph.add_edge("fundamentals_analyst", "news_analyst")
    graph.add_edge("news_analyst",         "sentiment_analyst")
    graph.add_edge("sentiment_analyst",    "chart_reader")

    # Specialist chain → merge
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


# ── Phase 2 simple graph (no fact-check gate) ─────────────────────────────────
#
# Spec: "No fact-check gate yet — we'll add that in Phase 3."
# Wires: Researcher → Analyst → Optimist → Skeptic →
#         Optimist-Rebuttal → Skeptic-Rebuttal → Judge → END
#
# This is used by demo_phase2_simple.py and the Phase-2 unit tests that
# verify trace ordering and evidence-citation behaviour without the gate.
# The full debate_graph (with gate + confidence) is unaffected.

def build_simple_graph() -> StateGraph:
    """
    Phase 2 workflow: debate pipeline without the fact-check gate or
    confidence node.  Identical agent chain to build_graph() up to and
    including Judge, then terminates immediately.

    Node order reflected in the trace:
      Researcher → FundamentalsAnalyst → NewsAnalyst → SentimentAnalyst
      → ChartReader → Analyst → Optimist → Skeptic
      → Optimist-Rebuttal → Skeptic-Rebuttal → Judge → END
    """
    graph = StateGraph(GraphState)

    graph.add_node("researcher",           run_researcher)
    graph.add_node("fundamentals_analyst", run_fundamentals_analyst)
    graph.add_node("news_analyst",         run_news_analyst)
    graph.add_node("sentiment_analyst",    run_sentiment_analyst)
    graph.add_node("chart_reader",         run_chart_reader)
    graph.add_node("analyst",             run_analyst)
    graph.add_node("optimist",            run_optimist)
    graph.add_node("skeptic",             run_skeptic)
    graph.add_node("optimist_rebuttal",   run_optimist_rebuttal)
    graph.add_node("skeptic_rebuttal",    run_skeptic_rebuttal)
    graph.add_node("judge",               run_judge)

    graph.set_entry_point("researcher")
    graph.add_edge("researcher",           "fundamentals_analyst")
    graph.add_edge("fundamentals_analyst", "news_analyst")
    graph.add_edge("news_analyst",         "sentiment_analyst")
    graph.add_edge("sentiment_analyst",    "chart_reader")
    graph.add_edge("chart_reader",         "analyst")
    graph.add_edge("analyst",             "optimist")
    graph.add_edge("optimist",            "skeptic")
    graph.add_edge("skeptic",             "optimist_rebuttal")
    graph.add_edge("optimist_rebuttal",   "skeptic_rebuttal")
    graph.add_edge("skeptic_rebuttal",    "judge")
    graph.add_edge("judge",               END)

    return graph.compile()


# Module-level compiled graph singletons
debate_graph = build_graph()          # full graph: gate + confidence (Phase 3+)
simple_debate_graph = build_simple_graph()  # Phase 2: debate only, no gate
