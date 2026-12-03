"""
demo_phase2.py
--------------
Phase 2 demonstration: runs the full debate pipeline for a single ticker
and prints the debate transcript + verdict.

Usage (from the investdebate/ directory):
    python demo_phase2.py [TICKER]

Requires OPENROUTER_API_KEY in .env.
"""

from __future__ import annotations

import json
import logging
import sys
import os
from datetime import date

sys.path.insert(0, os.path.dirname(__file__))
logging.basicConfig(level=logging.WARNING)  # suppress LangGraph internal noise

from dotenv import load_dotenv
load_dotenv()

from app.graph.state import GraphState
from app.graph.workflow import debate_graph


def _val(v) -> str:
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def print_debate(state: GraphState) -> None:
    ticker = state.ticker
    sep = "=" * 64

    print(f"\n{sep}")
    print(f"  InvestDebate — {ticker}")
    print(sep)

    # ── Evidence summary ───────────────────────────────────────────────────────
    ep = state.evidence_pack
    counts = {}
    for ev in ep:
        counts[ev.type] = counts.get(ev.type, 0) + 1
    print(f"\n[Evidence Pack]  {len(ep)} items  {counts}")

    # ── Analyst brief ──────────────────────────────────────────────────────────
    brief = state.analyst_brief
    if brief:
        print("\n[Analyst Brief]")
        print("  Positives:")
        for p in brief.positives:
            print(f"    + {p}")
        print("  Risks:")
        for r in brief.risks:
            print(f"    - {r}")
        print("  Notable numbers:")
        for n in brief.notable_numbers:
            print(f"    # {n}")
        if brief.data_gaps:
            print("  Data gaps:")
            for g in brief.data_gaps:
                print(f"    ? {g}")
    else:
        print("\n[Analyst Brief]  not produced")

    # ── Bull case ──────────────────────────────────────────────────────────────
    bull = state.bull_case
    if bull:
        print("\n[Optimist — Bull Case]")
        for c in bull.claims:
            print(f"  ▲ {c}")
        if bull.rebuttal:
            print(f"\n  [Optimist Rebuttal]\n  {bull.rebuttal}")
    else:
        print("\n[Bull Case]  not produced")

    # ── Bear case ──────────────────────────────────────────────────────────────
    bear = state.bear_case
    if bear:
        print("\n[Skeptic — Bear Case]")
        for c in bear.claims:
            print(f"  ▼ {c}")
        if bear.rebuttal:
            print(f"\n  [Skeptic Rebuttal]\n  {bear.rebuttal}")
    else:
        print("\n[Bear Case]  not produced")

    # ── Verdict ────────────────────────────────────────────────────────────────
    verdict = state.verdict
    if verdict:
        v_symbol = {"BUY": "✅", "HOLD": "⚖️", "AVOID": "❌"}.get(verdict.verdict, "?")
        print(f"\n{sep}")
        print(f"  VERDICT: {v_symbol}  {verdict.verdict}")
        print(sep)
        print(f"\n  {verdict.reasoning}\n")
        print("  Top Bull Points:")
        for p in verdict.bull_points:
            print(f"    ▲ {p}")
        print("  Top Bear Points:")
        for p in verdict.bear_points:
            print(f"    ▼ {p}")
        print("  Key Risks:")
        for r in verdict.key_risks:
            print(f"    ⚠ {r}")
        ss = verdict.sub_scores
        def _fmt(v): return f"{v:.1f}" if v is not None else "N/A"
        print(
            f"\n  Sub-scores  fundamentals={_fmt(ss.fundamentals)}  growth={_fmt(ss.growth)}  "
            f"valuation={_fmt(ss.valuation)}  sentiment={_fmt(ss.sentiment)}  technicals={_fmt(ss.technicals)}"
        )
    else:
        print("\n[Verdict]  not produced")

    # ── Confidence breakdown ───────────────────────────────────────────────────
    conf = state.confidence
    if conf:
        def _pct(v) -> str:
            return f"{v:.2f}" if v is not None else "N/A"

        print(f"\n[Confidence Score]  {conf.score}/100")
        print(f"  ⚠  NOT a calibrated probability — heuristic formula only")
        print(f"  evidence_coverage   {conf.evidence_coverage:.2f}")
        print(f"  data_recency        {conf.data_recency_score:.2f}")
        print(f"  fact_check_pass     {_pct(conf.fact_check_pass_rate)}")
        print(f"  argument_gap        {conf.argument_gap:.2f}")
        print(f"  signal_agreement    {_pct(conf.signal_agreement)}")
        print(f"  → {conf.explanation}")
    else:
        print("\n[Confidence Score]  not computed")

    # ── Errors & trace ─────────────────────────────────────────────────────────
    if state.fetch_errors:
        print(f"\n[fetch_errors]  {len(state.fetch_errors)} item(s)")
        for e in state.fetch_errors:
            print(f"  ⚠  {e}")

    print(f"\n[Trace]  {len(state.trace)} agent call(s)")
    for t in state.trace:
        retry = f" [retry {t.retry_number}]" if t.retry_number else ""
        fc = f" ✗ {t.fact_check_failures[0][:60]}" if t.fact_check_failures else ""
        print(f"  {t.agent:25s}{retry}  {t.output_summary[:80]}{fc}")


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(f"Running full debate for {ticker} …")

    initial = GraphState(ticker=ticker)
    result = debate_graph.invoke(initial)

    # LangGraph returns a dict; reconstruct the model for display
    final_state = GraphState(**result) if isinstance(result, dict) else result
    print_debate(final_state)
