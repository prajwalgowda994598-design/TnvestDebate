"""
app/graph/workflow.py
---------------------
LangGraph StateGraph for the InvestDebate pipeline.

Phase 1 graph — parallel specialist analyst fan-out:

  Researcher
    → Specialists (one node, four concurrent branches, merged in fixed order)
        FundamentalsAnalyst   (price + fundamental evidence)
        NewsAnalyst           (news + filing evidence)
        SentimentAnalyst      (headlines only; honest about missing social data)
        ChartReader           (pure-Python indicators + optional LLM interpretation)
    → Analyst (merge)       (synthesises all four briefs into one AnalystBrief)
    → Optimist → Skeptic
    → Optimist-Rebuttal → Skeptic-Rebuttal
    → CitationValidator → Judge
    → Fact-Check Gate ──► (failures?) ──► Retry Node ──► Judge
                       └─► (pass / max retries) ──► Confidence → END

Parallel specialists
--------------------
The four specialists read disjoint slices of the Evidence Pack and are
independent of each other, so they run concurrently in a thread pool inside a
single `specialists` node.  A wrapper node (rather than LangGraph fan-out edges)
is used because every node returns `trace: state.trace + [...]` and the state
has no reducers — concurrent writes to the same key would raise
InvalidUpdateError.  Results are merged in a fixed order (Fundamentals, News,
Sentiment, ChartReader) so the trace is deterministic.

Failed specialist branches are recorded in trace and fetch_errors but do NOT
abort the pipeline.  The Analyst merge node synthesises whatever is available,
falling back to raw evidence if all specialist branches failed.

Retry logic
-----------
Same as before: FactCheckGate → RetryCoordinator → Judge (max MAX_RETRIES).
The CitationValidator removes ungrounded debate claims before Judge and retains
their failures for confidence scoring. After max retries, confidence is computed with a penalty.
If verdict is None (all LLM calls failed), run_failed is set True.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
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
from app.graph.state import AgentCall, Argument, GraphState
from app.verify.confidence import compute_confidence
from app.verify.fact_check import FactCheckResult, run_fact_check, validate_text

log = logging.getLogger(__name__)

MAX_RETRIES = max(0, int(os.getenv("FACTCHECK_MAX_RETRIES", "0")))


# ── Parallel specialist node ───────────────────────────────────────────────────

_SPECIALISTS = (
    run_fundamentals_analyst,
    run_news_analyst,
    run_sentiment_analyst,
    run_chart_reader,
)
_SPECIALIST_NAMES = (
    "FundamentalsAnalyst",
    "NewsAnalyst",
    "SentimentAnalyst",
    "ChartReader",
)


def run_specialists(state: GraphState) -> dict:
    """
    Run the four specialist agents concurrently and merge their updates.

    Each specialist returns a partial update built from the same input state, so
    list/dict keys are merged by taking only what each branch added:
      trace / fetch_errors → appended in specialist order
      reachable_sources    → dict-merged
      everything else      → written by exactly one specialist
    """
    t0 = time.perf_counter()
    with ThreadPoolExecutor(
        max_workers=len(_SPECIALISTS), thread_name_prefix="specialist"
    ) as pool:
        futures = [pool.submit(fn, state) for fn in _SPECIALISTS]

    n_trace = len(state.trace)
    n_errors = len(state.fetch_errors)
    merged: dict = {
        "trace": list(state.trace),
        "fetch_errors": list(state.fetch_errors),
        "reachable_sources": dict(state.reachable_sources),
    }
    for specialist_name, future in zip(_SPECIALIST_NAMES, futures):
        try:
            result = future.result()
        except Exception as exc:
            error = f"{specialist_name}: specialist failed: {exc}"
            log.warning(error)
            merged["fetch_errors"].append(error)
            merged["trace"].append(
                AgentCall(
                    agent=specialist_name,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    input_summary=f"ticker={state.ticker}",
                    output_summary=f"FAILED: {exc}",
                )
            )
            continue

        for key, value in result.items():
            if key == "trace":
                merged["trace"].extend(value[n_trace:])
            elif key == "fetch_errors":
                merged["fetch_errors"].extend(value[n_errors:])
            elif key == "reachable_sources":
                merged["reachable_sources"].update(value)
            else:
                merged[key] = value

    elapsed = time.perf_counter() - t0
    print(f"[TIMING] Specialists (parallel): {elapsed:.1f}s")
    return merged


# ── Rebuttal wrapper nodes ─────────────────────────────────────────────────────

def run_optimist_rebuttal(state: GraphState) -> dict:
    """Second pass: Optimist writes rebuttal to the bear case."""
    return run_optimist(state)


def run_skeptic_rebuttal(state: GraphState) -> dict:
    """Second pass: Skeptic writes rebuttal to the Optimist rebuttal."""
    return run_skeptic(state)


# ── Citation validation node ───────────────────────────────────────────────────

def run_citation_validator(state: GraphState) -> dict:
    """Remove unsupported debate claims before they reach the Judge."""
    evidence_index = {
        evidence.id: evidence.value_or_text for evidence in state.evidence_pack
    }
    checked = FactCheckResult()
    removed_claims = 0
    removed_rebuttals = 0

    def filter_argument(
        argument: Argument | None,
        agent: str,
    ) -> Argument | None:
        nonlocal removed_claims, removed_rebuttals
        if argument is None:
            return None

        valid_claims = []
        for index, claim in enumerate(argument.claims, 1):
            check = validate_text(
                claim,
                f"{agent} claim {index}",
                evidence_index,
                require_citation=True,
            )
            checked.merge(check)
            if check.failures:
                removed_claims += 1
            else:
                valid_claims.append(claim)

        rebuttal = argument.rebuttal
        if rebuttal:
            check = validate_text(
                rebuttal,
                f"{agent} rebuttal",
                evidence_index,
                require_citation=True,
            )
            checked.merge(check)
            if check.failures:
                rebuttal = None
                removed_rebuttals += 1

        return argument.model_copy(
            update={"claims": valid_claims, "rebuttal": rebuttal}
        )

    bull_case = filter_argument(state.bull_case, "Optimist")
    bear_case = filter_argument(state.bear_case, "Skeptic")
    failures = state.citation_validation_failures + checked.failures
    trace_entry = AgentCall(
        agent="CitationValidator",
        timestamp=datetime.now(timezone.utc).isoformat(),
        input_summary=f"evidence_items={len(state.evidence_pack)}",
        output_summary=(
            f"citations_checked={checked.total_citations}, "
            f"failures={len(checked.failures)}, "
            f"claims_removed={removed_claims}, "
            f"rebuttals_removed={removed_rebuttals}"
        ),
        fact_check_failures=checked.failures,
    )
    return {
        "bull_case": bull_case,
        "bear_case": bear_case,
        "citation_validation_failures": failures,
        "citation_validation_total": (
            state.citation_validation_total + checked.total_citations
        ),
        "citation_validation_passed": (
            state.citation_validation_passed + checked.passed_citations
        ),
        "trace": state.trace + [trace_entry],
    }


def _fact_check_final_output(state: GraphState) -> FactCheckResult:
    """Combine pre-Judge debate checks with the Judge's final citations."""
    result = FactCheckResult(
        failures=list(state.citation_validation_failures),
        total_citations=state.citation_validation_total,
        passed_citations=state.citation_validation_passed,
    )
    result.merge(run_fact_check(state, include_debate=False))
    return result


# ── Fact-Check Gate node ───────────────────────────────────────────────────────

def run_fact_check_gate(state: GraphState) -> dict:
    """
    Deterministic node: checks all agent outputs against the evidence pack.
    Does NOT call any LLM.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    fc_result = _fact_check_final_output(state)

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

    fc_result = _fact_check_final_output(state)

    if fc_result.failures:
        errors.append(
            f"Confidence: {len(fc_result.failures)} unverifiable citation(s) "
            f"remain after {state.retry_count} Judge retries: "
            + "; ".join(fc_result.failures[:3])
        )
        log.warning(
            "%d unverifiable citations remain after %d Judge retries",
            len(fc_result.failures),
            state.retry_count,
        )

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
    retries_left  = state.retry_count < MAX_RETRIES
    judge_has_failures = any(
        failure.startswith("Judge ") for failure in state.fact_check_failures
    )

    # Do NOT retry if the Judge produced no verdict — this means the LLM is
    # down (rate-limited / 429).  Retrying just wastes more API calls.
    judge_failed = state.verdict is None

    # A Judge retry cannot repair invalid citations in the Optimist/Skeptic
    # outputs, so only retry when the Judge's own output failed verification.
    if judge_has_failures and retries_left and not judge_failed:
        return "retry"
    return "confidence"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # Researcher
    graph.add_node("researcher",            run_researcher)

    # Specialists: Fundamentals, News, Sentiment, ChartReader run concurrently
    graph.add_node("specialists",           run_specialists)

    # Merge: synthesise specialist briefs into AnalystBrief
    graph.add_node("analyst",              run_analyst)

    # Debate
    graph.add_node("optimist",             run_optimist)
    graph.add_node("skeptic",              run_skeptic)
    graph.add_node("optimist_rebuttal",    run_optimist_rebuttal)
    graph.add_node("skeptic_rebuttal",     run_skeptic_rebuttal)
    graph.add_node("citation_validator",   run_citation_validator)
    graph.add_node("judge",                run_judge)

    # Verification
    graph.add_node("fact_check_gate",      run_fact_check_gate)
    graph.add_node("retry",                run_retry)
    graph.add_node("confidence",           run_confidence)

    # ── Edges ──────────────────────────────────────────────────────────────────

    # Researcher → specialists (parallel) → merge
    graph.set_entry_point("researcher")
    graph.add_edge("researcher",           "specialists")
    graph.add_edge("specialists",          "analyst")

    # Debate pipeline
    graph.add_edge("analyst",              "optimist")
    graph.add_edge("optimist",             "skeptic")
    graph.add_edge("skeptic",              "optimist_rebuttal")
    graph.add_edge("optimist_rebuttal",    "skeptic_rebuttal")
    graph.add_edge("skeptic_rebuttal",     "citation_validator")
    graph.add_edge("citation_validator",   "judge")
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
      → ChartReader (all four from the parallel specialists node)
      → Analyst → Optimist → Skeptic
      → Optimist-Rebuttal → Skeptic-Rebuttal → Judge → END
    """
    graph = StateGraph(GraphState)

    graph.add_node("researcher",           run_researcher)
    graph.add_node("specialists",          run_specialists)
    graph.add_node("analyst",             run_analyst)
    graph.add_node("optimist",            run_optimist)
    graph.add_node("skeptic",             run_skeptic)
    graph.add_node("optimist_rebuttal",   run_optimist_rebuttal)
    graph.add_node("skeptic_rebuttal",    run_skeptic_rebuttal)
    graph.add_node("judge",               run_judge)

    graph.set_entry_point("researcher")
    graph.add_edge("researcher",           "specialists")
    graph.add_edge("specialists",          "analyst")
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
