"""Tests for app/debate_replay.py (pure functions, no network)."""

from __future__ import annotations

import json
from datetime import date

from app.debate_replay import build_replay
from app.graph.state import (
    AgentCall, Argument, ConfidenceBreakdown, Evidence, GraphState, JudgeVerdict, SubScores,
)


def _call(agent: str, ts: str, summary: str = "ok") -> AgentCall:
    return AgentCall(agent=agent, timestamp=ts, input_summary="t", output_summary=summary)


def _state(**kw) -> GraphState:
    base = dict(
        ticker="TCS.NS", run_id="r1",
        evidence_pack=[Evidence(id="E1", type="fundamental", source="yf", date=date.today(),
                                value_or_text=28.5, description="P/E")],
        bull_case=Argument(claims=["Margins hold (E1)", "Cheap vs peers (E9)"], rebuttal="Still cheap (E1)"),
        bear_case=Argument(claims=["Valuation rich (E1)"], rebuttal="Growth slowing"),
        verdict=JudgeVerdict(verdict="HOLD", reasoning="Balanced (E1).", bull_points=["Margins (E1)"],
                             bear_points=["Valuation (E1)"], key_risks=["Macro"],
                             sub_scores=SubScores(fundamentals=6.0)),
        confidence=ConfidenceBreakdown(score=62, evidence_coverage=0.7, data_recency_score=1.0,
                                       fact_check_pass_rate=1.0, argument_gap=0.1,
                                       signal_agreement=None, explanation="x"),
        trace=[_call("Optimist", "2026-01-01T10:00:00+00:00"), _call("Skeptic", "2026-01-01T10:01:00+00:00"),
               _call("Optimist-Rebuttal", "2026-01-01T10:02:00+00:00"),
               _call("Skeptic-Rebuttal", "2026-01-01T10:03:00+00:00"),
               _call("Judge", "2026-01-01T10:04:00+00:00")],
    )
    base.update(kw)
    return GraphState(**base)


def test_two_rounds_in_graph_order_with_timestamps():
    r = build_replay(_state())
    assert [x["round"] for x in r["rounds"]] == [1, 2]
    assert [x["title"] for x in r["rounds"]] == ["Opening claims", "Rebuttals"]
    assert r["rounds"][0]["bull"]["timestamp"] == "2026-01-01T10:00:00+00:00"
    assert r["rounds"][1]["bear"]["timestamp"] == "2026-01-01T10:03:00+00:00"
    assert len(r["rounds"][0]["bull"]["items"]) == 2
    assert len(r["rounds"][1]["bull"]["items"]) == 1
    assert r["notes"] == []


def test_citations_are_checked_against_the_evidence_pack():
    cites = {c["id"]: c for c in build_replay(_state())["rounds"][0]["bull"]["items"][1]["citations"]}
    assert cites["E9"]["found"] is False
    first = build_replay(_state())["rounds"][0]["bull"]["items"][0]["citations"][0]
    assert first == {"id": "E1", "found": True, "description": "P/E"}


def test_duplicate_citations_are_listed_once():
    s = _state(bull_case=Argument(claims=["a (E1) and again (E1)"]))
    assert len(build_replay(s)["rounds"][0]["bull"]["items"][0]["citations"]) == 1


def test_judge_block():
    j = build_replay(_state())["judge"]
    assert j["verdict"] == "HOLD" and j["confidence"] == 62
    assert j["timestamp"] == "2026-01-01T10:04:00+00:00"
    assert j["sub_scores"]["fundamentals"] == 6.0 and j["sub_scores"]["growth"] is None
    assert j["key_risks"][0]["text"] == "Macro"


def test_judge_timestamp_skips_failed_attempts():
    s = _state(trace=[_call("Judge", "2026-01-01T10:04:00+00:00"),
                      _call("Judge", "2026-01-01T10:09:00+00:00", "FAILED: boom")])
    assert build_replay(s)["judge"]["timestamp"] == "2026-01-01T10:04:00+00:00"


def test_failed_skeptic_is_reported_not_hidden():
    s = _state(bear_case=None,
               trace=[_call("Optimist", "t"), _call("Skeptic", "t", "FAILED: LLM call failed: 503")])
    r = build_replay(s)
    assert r["rounds"][0]["bear"] is None
    assert any("Skeptic claims missing" in n and "503" in n for n in r["notes"])


def test_missing_rebuttals_drop_round_two():
    s = _state(bull_case=Argument(claims=["x"]), bear_case=Argument(claims=["y"]))
    r = build_replay(s)
    assert [x["round"] for x in r["rounds"]] == [1]
    assert sum("rebuttal missing" in n for n in r["notes"]) == 2


def test_no_verdict_gives_no_judge_and_a_note():
    r = build_replay(_state(verdict=None, confidence=None, run_failed=True,
                            run_failure_reasons=["Judge: LLM call failed"]))
    assert r["judge"] is None
    assert any("no verdict" in n for n in r["notes"])
    assert r["run_failed"] is True


def test_retry_note_and_missing_confidence():
    r = build_replay(_state(retry_count=2, confidence=None))
    assert r["judge"]["confidence"] is None
    assert any("re-run 2 time" in n for n in r["notes"])


def test_result_is_json_serialisable():
    json.dumps(build_replay(_state()))
