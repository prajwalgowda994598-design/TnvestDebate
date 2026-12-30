"""
tests/test_speedups.py
----------------------
Tests for the latency work:
  - DataCache (app/cache.py) TTL / eviction behaviour
  - Researcher per-ticker evidence cache
  - run_specialists parallel node: runs concurrently, merges deterministically
"""

from __future__ import annotations

import threading
import time
from datetime import date, timedelta
from unittest.mock import patch

import pytest

from app.cache import DataCache
from app.graph.state import AgentCall, GraphState


# ── DataCache ──────────────────────────────────────────────────────────────────

class TestDataCache:
    def test_get_returns_none_when_missing(self):
        assert DataCache(ttl_sec=60).get("TCS.NS") is None

    def test_set_then_get_is_case_insensitive(self):
        c = DataCache(ttl_sec=60)
        c.set("tcs.ns", [1, 2])
        assert c.get("TCS.NS") == [1, 2]

    def test_entry_expires_after_ttl(self):
        c = DataCache(ttl_sec=0.05)
        c.set("AAPL", "x")
        time.sleep(0.1)
        assert c.get("AAPL") is None

    def test_ttl_zero_disables_cache(self):
        c = DataCache(ttl_sec=0)
        c.set("AAPL", "x")
        assert c.get("AAPL") is None

    def test_evicts_oldest_when_full(self):
        c = DataCache(ttl_sec=60, max_entries=2)
        c.set("A", 1)
        time.sleep(0.01)
        c.set("B", 2)
        time.sleep(0.01)
        c.set("C", 3)
        assert c.get("A") is None
        assert c.get("B") == 2 and c.get("C") == 3

    def test_clear(self):
        c = DataCache(ttl_sec=60)
        c.set("A", 1)
        c.clear()
        assert c.get("A") is None


# ── Researcher cache ───────────────────────────────────────────────────────────

def _price_rows() -> list[dict]:
    today = date.today()
    return [
        {"date": today - timedelta(days=40), "open": 1.0, "high": 2.0, "low": 1.0, "close": 100.0, "volume": 1},
        {"date": today, "open": 1.0, "high": 2.0, "low": 1.0, "close": 110.0, "volume": 1},
    ]


class TestResearcherCache:
    @pytest.fixture(autouse=True)
    def _use_enabled_cache(self, monkeypatch):
        from app.agents import researcher

        monkeypatch.setattr(researcher, "_research_cache", DataCache(ttl_sec=300))

    def _run(self, ticker="AAPL", prices=None, fund=None, headlines=None):
        from app.agents.researcher import run_researcher
        prices = (_price_rows(), None) if prices is None else prices
        fund = ({"Trailing P/E": 25.0, "Currency": "USD"}, []) if fund is None else fund
        headlines = ([], []) if headlines is None else headlines
        with patch("app.agents.researcher.fetch_price_history", return_value=prices) as p, \
             patch("app.agents.researcher.fetch_fundamentals", return_value=fund) as f, \
             patch("app.agents.researcher.fetch_headlines", return_value=headlines) as h:
            result = run_researcher(GraphState(ticker=ticker))
        return result, p, f, h

    def test_second_run_is_served_from_cache(self):
        first, p1, f1, h1 = self._run()
        second, p2, f2, h2 = self._run()

        assert p1.call_count == f1.call_count == h1.call_count == 1
        assert p2.call_count == f2.call_count == h2.call_count == 0
        assert [e.id for e in second["evidence_pack"]] == [e.id for e in first["evidence_pack"]]
        assert "(cached)" in second["trace"][-1].output_summary

    def test_cache_is_per_ticker(self):
        self._run("AAPL")
        _, p, _, _ = self._run("MSFT")
        assert p.call_count == 1

    def test_failed_fetch_is_not_cached(self):
        self._run(prices=([], "boom"))
        _, p, _, _ = self._run()
        assert p.call_count == 1  # previous failure was not replayed

    def test_cached_run_does_not_share_list_with_cache(self):
        first, *_ = self._run()
        first["evidence_pack"].clear()
        second, *_ = self._run()
        assert len(second["evidence_pack"]) > 0


# ── Parallel specialists ───────────────────────────────────────────────────────

def _fake_specialist(name: str, key: str, delay: float, barrier: threading.Barrier | None = None):
    def _fn(state: GraphState) -> dict:
        if barrier is not None:
            barrier.wait(timeout=5)  # only passes if all four run at the same time
        time.sleep(delay)
        return {
            key: f"{name}-result",
            "fetch_errors": list(state.fetch_errors) + [f"{name} warning"],
            "trace": state.trace + [AgentCall(
                agent=name, timestamp="t", input_summary="i", output_summary="o")],
            "reachable_sources": {**state.reachable_sources, name: ["x"]},
        }
    return _fn


class TestRunSpecialists:
    def test_runs_concurrently_and_merges_in_fixed_order(self):
        from app.graph import workflow

        barrier = threading.Barrier(4)
        fakes = (
            _fake_specialist("FundamentalsAnalyst", "fundamentals_brief", 0.15, barrier),
            _fake_specialist("NewsAnalyst",         "news_brief",         0.01, barrier),
            _fake_specialist("SentimentAnalyst",    "sentiment_brief",    0.08, barrier),
            _fake_specialist("ChartReader",         "technicals",         0.0,  barrier),
        )
        base = GraphState(
            ticker="T",
            trace=[AgentCall(agent="Researcher", timestamp="t", input_summary="i", output_summary="o")],
            fetch_errors=["pre-existing"],
            reachable_sources={"Researcher": ["price"]},
        )

        with patch.object(workflow, "_SPECIALISTS", fakes):
            out = workflow.run_specialists(base)  # would raise BrokenBarrierError if sequential

        assert [t.agent for t in out["trace"]] == [
            "Researcher", "FundamentalsAnalyst", "NewsAnalyst", "SentimentAnalyst", "ChartReader",
        ]
        assert out["fetch_errors"] == [
            "pre-existing",
            "FundamentalsAnalyst warning", "NewsAnalyst warning",
            "SentimentAnalyst warning", "ChartReader warning",
        ]
        assert set(out["reachable_sources"]) == {
            "Researcher", "FundamentalsAnalyst", "NewsAnalyst", "SentimentAnalyst", "ChartReader",
        }
        assert out["fundamentals_brief"] == "FundamentalsAnalyst-result"
        assert out["news_brief"] == "NewsAnalyst-result"
        assert out["sentiment_brief"] == "SentimentAnalyst-result"
        assert out["technicals"] == "ChartReader-result"

    def test_exception_in_one_specialist_is_reported_without_losing_other_results(self):
        from app.graph import workflow

        def boom(state):
            raise RuntimeError("specialist exploded")

        fakes = (_fake_specialist("A", "fundamentals_brief", 0), boom)
        with patch.object(workflow, "_SPECIALISTS", fakes):
            out = workflow.run_specialists(GraphState(ticker="T"))

        assert out["fundamentals_brief"] == "A-result"
        assert "NewsAnalyst: specialist failed: specialist exploded" in out["fetch_errors"]
        assert out["trace"][-1].agent == "NewsAnalyst"
        assert out["trace"][-1].output_summary == "FAILED: specialist exploded"

    def test_graphs_wire_specialists_node(self):
        from app.graph.workflow import debate_graph, simple_debate_graph
        for g in (debate_graph, simple_debate_graph):
            nodes = set(g.nodes)
            assert "specialists" in nodes
            assert "fundamentals_analyst" not in nodes
