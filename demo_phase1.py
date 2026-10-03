"""
demo_phase1.py
--------------
Phase 1 demonstration script.

Runs the Researcher agent for a US ticker (AAPL) and an Indian NSE ticker
(RELIANCE.NS), then prints the evidence pack for each.

Usage (from the investdebate/ directory):
    python demo_phase1.py

No API key needed — the LLM news cleanup step is optional and will be skipped
gracefully if OPENROUTER_API_KEY is not set.
"""

from __future__ import annotations

import json
import sys
from datetime import date

# ── allow running from the investdebate/ directory ────────────────────────────
import os
sys.path.insert(0, os.path.dirname(__file__))

from app.agents.researcher import run_researcher
from app.graph.state import GraphState


def _serialise(obj):
    """JSON helper: convert date objects to ISO strings."""
    if isinstance(obj, date):
        return obj.isoformat()
    raise TypeError(f"Not serialisable: {type(obj)}")


def demo(ticker: str) -> None:
    print(f"\n{'='*60}")
    print(f"  Researcher demo — ticker: {ticker}")
    print(f"{'='*60}")

    state = GraphState(ticker=ticker)
    result = run_researcher(state)

    evidence_pack = result["evidence_pack"]
    fetch_errors = result["fetch_errors"]
    trace = result["trace"]

    print(f"\n[Evidence Pack]  {len(evidence_pack)} items\n")
    for ev in evidence_pack:
        val = ev.value_or_text
        # Truncate long text values for display
        if isinstance(val, str) and len(val) > 80:
            val = val[:80] + "…"
        print(
            f"  {ev.id:>4}  [{ev.type:<11}]  {str(ev.date):<12}  "
            f"{ev.description:<40}  {val}"
        )

    if fetch_errors:
        print(f"\n[fetch_errors]  {len(fetch_errors)} item(s)")
        for e in fetch_errors:
            print(f"  ⚠  {e}")

    print(f"\n[Trace entry]")
    for t in trace:
        print(f"  agent={t.agent}  {t.output_summary}")


if __name__ == "__main__":
    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "RELIANCE.NS"]
    for t in tickers:
        demo(t)
