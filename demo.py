"""
demo.py
-------
Phase 1 Data Layer demonstration script.

Runs the Researcher agent for:
  • AAPL  — US ticker (uses price history, fundamentals, news, SEC EDGAR)
  • TCS.NS — Indian NSE ticker (uses price history, fundamentals, news;
              EDGAR is gracefully skipped)

Prints the EvidencePack as formatted JSON and shows any fetch_errors.

Usage (from the investdebate/ directory):
    python demo.py

No OPENROUTER_API_KEY is required — the LLM news-cleanup step is optional
and skipped gracefully when the key is not present.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date

# Allow running from the investdebate/ directory directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.agents.researcher import run_researcher
from app.graph.state import GraphState


def _json_default(obj):
    """JSON serialiser helper: convert date/Evidence objects."""
    if isinstance(obj, date):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def demo(ticker: str) -> None:
    print(f"\n{'=' * 64}")
    print(f"  InvestDebate — Phase 1 Researcher Demo  |  {ticker}")
    print(f"{'=' * 64}")

    state = GraphState(ticker=ticker)
    result = run_researcher(state)

    evidence_pack: list = result["evidence_pack"]
    fetch_errors: list[str] = result["fetch_errors"]
    trace = result["trace"]

    # ── Evidence pack as formatted JSON ──────────────────────────────────────
    print(f"\n[Evidence Pack]  {len(evidence_pack)} items\n")

    pack_json = [
        {
            "id":             ev.id,
            "type":           ev.type,
            "source":         ev.source,
            "date":           ev.date.isoformat(),
            "value_or_text":  (
                ev.value_or_text[:120] + "…"
                if isinstance(ev.value_or_text, str) and len(ev.value_or_text) > 120
                else ev.value_or_text
            ),
            "unit":           ev.unit,
            "description":    ev.description,
        }
        for ev in evidence_pack
    ]
    print(json.dumps(pack_json, indent=2, default=_json_default))

    # ── Summary by type ───────────────────────────────────────────────────────
    type_counts: dict[str, int] = {}
    for ev in evidence_pack:
        type_counts[ev.type] = type_counts.get(ev.type, 0) + 1

    print(f"\n[Summary]")
    for t, n in sorted(type_counts.items()):
        print(f"  {t:<14} {n} items")
    print(f"  {'TOTAL':<14} {len(evidence_pack)} items")

    # ── Success-criteria check ────────────────────────────────────────────────
    if ticker == "AAPL":
        threshold = 8
    elif ticker.upper().endswith((".NS", ".BO")):
        threshold = 5
    else:
        threshold = 1

    status = "✓ PASS" if len(evidence_pack) >= threshold else "✗ FAIL"
    print(f"\n[Criteria]  ≥{threshold} evidence items → {status} ({len(evidence_pack)} items)")

    # ── Fetch errors ──────────────────────────────────────────────────────────
    if fetch_errors:
        print(f"\n[Fetch Errors]  {len(fetch_errors)} item(s) could not be retrieved:")
        for i, err in enumerate(fetch_errors, start=1):
            print(f"  {i:>2}. {err}")
    else:
        print("\n[Fetch Errors]  none")

    # ── Trace ─────────────────────────────────────────────────────────────────
    print(f"\n[Trace]")
    for entry in trace:
        print(f"  agent={entry.agent}  {entry.output_summary}")


if __name__ == "__main__":
    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "TCS.NS"]
    for ticker in tickers:
        demo(ticker)
    print(f"\n{'=' * 64}")
    print("  Demo complete.")
    print(f"{'=' * 64}\n")
