"""
tests/test_api.py
-----------------
Unit tests for the FastAPI endpoints.

All debate graph execution is mocked so no LLM or network calls are made.
Tests cover:
  - POST /analyze returns run_id
  - GET /trace/{run_id} returns 202 while running, 200 when done, 404 for unknown
  - GET /stream/{run_id} returns SSE events ending with 'done'
  - POST /analyze with empty ticker returns 400
"""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.graph.state import (
    Argument,
    ConfidenceBreakdown,
    Evidence,
    GraphState,
    JudgeVerdict,
    SubScores,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_ticker_validation():
    """
    Default: /analyze's pre-run ticker validation succeeds for every test.
    Tests that specifically exercise validation behaviour re-patch
    app.api.validate_ticker inside the test (inner patch wins).
    """
    with patch("app.api.validate_ticker", return_value=([{"close": 100.0}], None)):
        yield

def _mock_final_state(ticker: str = "TEST", run_id: str = "test-run-id") -> GraphState:
    """Build a realistic completed GraphState for mocking."""
    ev = Evidence(
        id="E1", type="fundamental", source="yf",
        date=date.today(), value_or_text=28.5, description="P/E",
    )
    verdict = JudgeVerdict(
        verdict="HOLD",
        reasoning="Balanced case.",
        bull_points=["Growth (E1)", "Margins (E1)", "Brand (E1)"],
        bear_points=["Valuation (E1)", "Debt (E1)", "Competition (E1)"],
        key_risks=["Macro risk (E1)"],
        sub_scores=SubScores(
            fundamentals=6.0, growth=7.0, valuation=4.0,
            sentiment=5.0, technicals=None,
        ),
    )
    confidence = ConfidenceBreakdown(
        score=62,
        evidence_coverage=0.75,
        data_recency_score=1.0,
        fact_check_pass_rate=1.0,
        argument_gap=0.15,
        signal_agreement=None,
        explanation="Pulled up by strong fact-check rate.",
    )
    from app.graph.state import AgentCall, AnalystBrief
    trace = [
        AgentCall(
            agent="Researcher", timestamp="2024-01-01T00:00:00+00:00",
            input_summary="ticker=TEST",
            output_summary="Evidence pack: 5 items",
        ),
        AgentCall(
            agent="Judge", timestamp="2024-01-01T00:01:00+00:00",
            input_summary="ticker=TEST",
            output_summary="verdict=HOLD",
        ),
        AgentCall(
            agent="FactCheckGate", timestamp="2024-01-01T00:02:00+00:00",
            input_summary="citations=3",
            output_summary="pass_rate=1.00, failures=0",
        ),
        AgentCall(
            agent="Confidence", timestamp="2024-01-01T00:03:00+00:00",
            input_summary="retry=0",
            output_summary="score=62",
        ),
    ]
    return GraphState(
        ticker=ticker,
        run_id=run_id,
        evidence_pack=[ev],
        verdict=verdict,
        confidence=confidence,
        trace=trace,
        fetch_errors=["EDGAR timeout"],
    )


# ── Client fixture ─────────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path):
    """
    TestClient with debate_graph mocked to avoid any real work.
    Uses a temp SQLite DB so tests never touch the real users.db.
    """
    tmp_db = tmp_path / "test_api_users.db"
    with patch("app.auth.DB_PATH", tmp_db):
        from app.auth import init_db
        init_db()
        from app.api import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ── POST /analyze ──────────────────────────────────────────────────────────────
# /analyze now requires auth by default (_REQUIRE_AUTH=True).
# Tests that need to post successfully patch _REQUIRE_AUTH=False to avoid
# wiring up a full user registration in every test; the auth-specific
# behaviour is tested separately below.

def _register_and_auth(client, email="analyst@x.com", password="pass12345") -> dict:
    """Register a user and return their auth headers."""
    client.post("/auth/register", json={"email": email, "name": "A", "password": password})
    token = client.post("/auth/login", json={"email": email, "password": password}
                        ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


class TestAnalyze:
    @pytest.mark.usefixtures("auth_required")
    def test_requires_auth_by_default(self, client):
        """/analyze without a token returns 401 when REQUIRE_AUTH=true."""
        resp = client.post("/analyze", json={"ticker": "AAPL"})
        assert resp.status_code == 401

    def test_returns_run_id_with_token(self, client):
        headers = _register_and_auth(client, "analyzetest@x.com")
        with patch("app.api.debate_graph") as mock_graph:
            final = _mock_final_state(ticker="RELIANCE.NS")
            mock_graph.invoke.return_value = final.model_dump()
            resp = client.post("/analyze", json={"ticker": "RELIANCE.NS"}, headers=headers)

        assert resp.status_code == 200
        data = resp.json()
        assert "run_id" in data
        assert data["ticker"] == "RELIANCE.NS"
        assert "message" in data

    @pytest.mark.usefixtures("auth_disabled")
    def test_rejects_empty_ticker(self, client):
        # Empty ticker check fires before auth; patch REQUIRE_AUTH off so we
        # test the validation logic independently of the token requirement.
        resp = client.post("/analyze", json={"ticker": ""})
        assert resp.status_code == 400

    def test_normalises_ticker_to_uppercase(self, client):
        headers = _register_and_auth(client, "upper@x.com")
        with patch("app.api.debate_graph") as mock_graph:
            final = _mock_final_state(ticker="TCS.NS")
            mock_graph.invoke.return_value = final.model_dump()
            resp = client.post("/analyze", json={"ticker": "tcs.ns"}, headers=headers)

        assert resp.status_code == 200
        assert resp.json()["ticker"] == "TCS.NS"

    def test_run_by_user_a_not_in_user_b_traces(self, client):
        """A run started by user A must not appear in user B's /traces list."""
        import sqlite3, datetime, app.auth as auth_mod, jwt as pyjwt

        # Register two users
        headers_a = _register_and_auth(client, "usera@x.com", "passapass")
        headers_b = _register_and_auth(client, "userb@x.com", "passbpass")

        # Decode IDs
        token_a = headers_a["Authorization"].split()[1]
        uid_a = pyjwt.decode(token_a, auth_mod.SECRET_KEY, algorithms=["HS256"])["id"]

        # Insert a trace belonging to user A directly
        with sqlite3.connect(auth_mod.DB_PATH) as conn:
            conn.execute(
                """INSERT INTO traces (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                ("run-usera", uid_a, "AAPL", "BUY",
                 json.dumps({"ticker": "AAPL", "run_id": "run-usera",
                             "trace": [], "fetch_errors": []}),
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

        # User A sees it
        assert any(r["id"] == "run-usera"
                   for r in client.get("/traces", headers=headers_a).json())

        # User B does NOT see it
        assert not any(r["id"] == "run-usera"
                       for r in client.get("/traces", headers=headers_b).json())


# ── GET /trace/{run_id} ────────────────────────────────────────────────────────
# /trace/{run_id} now requires a valid Bearer JWT (always-on auth).

def _auth_header(client) -> dict:
    """Register a test user and return an Authorization header dict."""
    import app.auth as auth_mod
    # Use a fresh temp DB path that is already initialised by the TestClient startup
    client.post("/auth/register", json={
        "email": "testuser@trace.com", "name": "Tester", "password": "testpass1",
    })
    resp = client.post("/auth/login", json={
        "email": "testuser@trace.com", "password": "testpass1",
    })
    token = resp.json().get("access_token", "")
    return {"Authorization": f"Bearer {token}"}


class TestGetTrace:
    def test_returns_401_without_token(self, client):
        """Unauthenticated request must be rejected."""
        assert client.get("/trace/nonexistent-id").status_code == 401

    def test_returns_404_for_unknown_run(self, client):
        headers = _auth_header(client)
        resp = client.get("/trace/nonexistent-id", headers=headers)
        assert resp.status_code == 404

    def test_returns_202_while_running(self, client):
        """Simulate a run still in progress; owner gets 202."""
        import app.api as api_module
        import app.auth as auth_mod
        import sqlite3, json, datetime

        # Register a user and get their ID
        reg = client.post("/auth/register", json={
            "email": "running@trace.com", "name": "R", "password": "runpass12",
        }).json()
        import jwt as pyjwt
        uid = pyjwt.decode(reg["access_token"], auth_mod.SECRET_KEY,
                           algorithms=["HS256"])["id"]

        fake_id = "in-progress-run-2"
        # Put None in _runs to signal "still running"
        api_module._runs[fake_id] = None

        # Also insert a placeholder trace row so ownership check passes
        with sqlite3.connect(auth_mod.DB_PATH) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO traces
                   (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (fake_id, uid, "TEST", None,
                 json.dumps({"ticker": "TEST", "run_id": fake_id,
                             "trace": [], "fetch_errors": []}),
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

        resp = client.get(f"/trace/{fake_id}",
                          headers={"Authorization": f"Bearer {reg['access_token']}"})
        assert resp.status_code == 202
        api_module._runs.pop(fake_id, None)

    def test_returns_200_with_state_when_done(self, client):
        import app.api as api_module
        import app.auth as auth_mod
        import sqlite3, datetime

        reg = client.post("/auth/register", json={
            "email": "done@trace.com", "name": "D", "password": "donepass12",
        }).json()
        import jwt as pyjwt
        uid = pyjwt.decode(reg["access_token"], auth_mod.SECRET_KEY,
                           algorithms=["HS256"])["id"]

        final = _mock_final_state(run_id="done-run-2")
        api_module._runs["done-run-2"] = final

        # Use model_dump_json() so date objects are serialized to strings
        # (json.dumps(model_dump()) fails on datetime.date fields).
        state_json = final.model_dump_json()

        # Persist to the traces table so ownership check finds it
        with sqlite3.connect(auth_mod.DB_PATH) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO traces
                   (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                ("done-run-2", uid, "TEST", "HOLD",
                 state_json,
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

        resp = client.get("/trace/done-run-2",
                          headers={"Authorization": f"Bearer {reg['access_token']}"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "TEST"
        assert data["verdict"]["verdict"] == "HOLD"
        api_module._runs.pop("done-run-2", None)


# ── GET /api/chart/{ticker} ───────────────────────────────────────────────────

class TestChartEndpoint:
    def test_requires_auth(self, client):
        resp = client.get("/api/chart/RELIANCE.NS?range=3M&interval=1d")
        assert resp.status_code == 401

    def test_returns_mocked_ohlcv(self, client):
        headers = _register_and_auth(client, "chart@x.com")
        payload = {
            "ticker": "RELIANCE.NS",
            "range": "3M",
            "interval": "1d",
            "currency": "INR",
            "fetched_at": "2026-12-09T10:00:00+00:00",
            "delayed": True,
            "intraday": False,
            "data": [{
                "time": "2026-12-09",
                "open": 1280.0,
                "high": 1290.0,
                "low": 1275.0,
                "close": 1284.0,
                "volume": 1000000,
            }],
        }
        with patch("app.api.fetch_chart_history", return_value=payload):
            resp = client.get(
                "/api/chart/reliance?range=3M&interval=1d",
                headers=headers,
            )
        assert resp.status_code == 200
        assert resp.json()["currency"] == "INR"
        assert resp.json()["delayed"] is True
        assert resp.json()["data"][0]["volume"] == 1000000

    def test_rejects_bad_ticker(self, client):
        headers = _register_and_auth(client, "chartbad@x.com")
        resp = client.get("/api/chart/AAPL.L?range=3M&interval=1d", headers=headers)
        assert resp.status_code == 400
        assert ".NS" in resp.json()["detail"]

    def test_failed_fetch_returns_503(self, client):
        headers = _register_and_auth(client, "chartfail@x.com")
        with patch(
            "app.api.fetch_chart_history",
            side_effect=RuntimeError("Exchange data source is unavailable"),
        ):
            resp = client.get("/api/chart/TCS.NS?range=1M&interval=1d", headers=headers)
        assert resp.status_code == 503
        assert "unavailable" in resp.json()["detail"]

    def test_empty_fetch_returns_404(self, client):
        headers = _register_and_auth(client, "chartempty@x.com")
        with patch(
            "app.api.fetch_chart_history",
            side_effect=LookupError("No chart data was returned"),
        ):
            resp = client.get("/api/chart/NOPE.NS?range=3M&interval=1d", headers=headers)
        assert resp.status_code == 404
        assert "No chart data" in resp.json()["detail"]


# ── GET /api/risk/{ticker} ────────────────────────────────────────────────────

class TestRiskEndpoint:
    @staticmethod
    def _chart(n=120):
        import random
        rng, p, bars = random.Random(2), 100.0, []
        for i in range(n):
            p *= 1 + rng.gauss(0.0003, 0.012)
            bars.append({"time": f"2026-01-{i % 28 + 1:02d}", "close": p})
        return {"data": bars}

    def test_requires_auth(self, client):
        assert client.get("/api/risk/TCS.NS").status_code == 401

    def test_returns_metrics(self, client):
        headers = _register_and_auth(client, "risk@x.com")
        with patch("app.api.fetch_chart_history", return_value=self._chart()), \
             patch("app.api.fetch_fundamentals",
                   return_value=({"Debt/Equity": 45.0, "Current Ratio": 2.0}, [])):
            resp = client.get("/api/risk/tcs", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["ticker"] == "TCS.NS"
        assert body["debt_to_equity"] == 0.45
        assert body["risk_level"] in {"low", "moderate", "high", "very_high"}

    def test_short_history_is_422(self, client):
        headers = _register_and_auth(client, "riskshort@x.com")
        with patch("app.api.fetch_chart_history", return_value=self._chart(10)), \
             patch("app.api.fetch_fundamentals", return_value=({}, [])):
            resp = client.get("/api/risk/TCS.NS", headers=headers)
        assert resp.status_code == 422

    def test_upstream_failure_is_503(self, client):
        headers = _register_and_auth(client, "riskfail@x.com")
        with patch("app.api.fetch_chart_history", side_effect=RuntimeError("source unavailable")):
            resp = client.get("/api/risk/TCS.NS", headers=headers)
        assert resp.status_code == 503


# ── GET /verification/{run_id} ────────────────────────────────────────────────

class TestVerificationEndpoint:
    def test_requires_auth(self, client):
        assert client.get("/verification/any-run").status_code == 401

    def test_returns_audit_for_run(self, client):
        headers = _register_and_auth(client, "audit@x.com")
        state = _mock_final_state(ticker="TCS.NS", run_id="audit-1")
        with patch("app.api._load_state", return_value=state):
            resp = client.get("/verification/audit-1", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["run_id"] == "audit-1" and body["ticker"] == "TCS.NS"
        assert body["total_items"] == 1
        assert body["summary"]["as_of_unknown"] == 1
        assert body["sources"][0]["name"] == "yf"

    def test_unknown_run_is_404(self, client):
        headers = _register_and_auth(client, "audit404@x.com")
        resp = client.get("/verification/nonexistent-run", headers=headers)
        assert resp.status_code == 404


# ── GET /api/debate/{run_id} ──────────────────────────────────────────────────

class TestDebateReplayEndpoint:
    def test_requires_auth(self, client):
        assert client.get("/api/debate/any-run").status_code == 401

    def test_returns_rounds_and_judge(self, client):
        from app.graph.state import Argument
        headers = _register_and_auth(client, "room@x.com")
        state = _mock_final_state(ticker="TCS.NS", run_id="room-1").model_copy(update={
            "bull_case": Argument(claims=["Margins (E1)"], rebuttal="Still true (E1)"),
            "bear_case": Argument(claims=["Valuation (E1)"], rebuttal="Rich"),
        })
        with patch("app.api._load_state", return_value=state):
            resp = client.get("/api/debate/room-1", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["ticker"] == "TCS.NS"
        assert [r["round"] for r in body["rounds"]] == [1, 2]
        assert body["judge"]["verdict"] == "HOLD" and body["judge"]["confidence"] == 62

    def test_unknown_run_is_404(self, client):
        headers = _register_and_auth(client, "room404@x.com")
        assert client.get("/api/debate/nonexistent-run", headers=headers).status_code == 404


# ── GET /health ────────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        # Disclaimer must be present
        assert "not financial advice" in resp.json()["disclaimer"].lower()


# ── GET /stream/{run_id} ───────────────────────────────────────────────────────

class TestStream:
    def test_returns_404_for_unknown_run(self, client):
        resp = client.get("/stream/unknown-run-id")
        assert resp.status_code == 404

    def test_live_stream_closes_after_plain_string_done_event(self, client):
        import asyncio
        import app.api as api_module

        run_id = "live-done-event-run"

        async def consume_live_stream():
            api_module._runs[run_id] = None
            queue = asyncio.Queue()
            queue.put_nowait(api_module._sse("done", "done"))
            api_module._sse_queues[run_id] = queue

            response = await api_module.stream(run_id)
            return [chunk async for chunk in response.body_iterator]

        try:
            chunks = asyncio.run(asyncio.wait_for(consume_live_stream(), timeout=1))
            assert chunks == [api_module._sse("done", "done")]
        finally:
            api_module._runs.pop(run_id, None)
            api_module._sse_queues.pop(run_id, None)

    def test_sse_endpoint_returns_200_and_done(self, client):
        """
        Mock the SSE event_generator so it yields a done event immediately,
        then verify the endpoint returns 200 with text/event-stream content-type
        and the done event in the body.  No asyncio.Queue cross-loop issues.
        """
        import app.api as api_module

        run_id = "stream-test-run"
        final = _mock_final_state(run_id=run_id)
        api_module._runs[run_id] = final
        # Put a sentinel in _sse_queues so the 404 guard passes
        api_module._sse_queues[run_id] = object()

        async def _instant_generator():
            yield 'event: done\ndata: "done"\n\n'

        try:
            with patch("app.api.StreamingResponse") as mock_sr:
                # Capture what the endpoint would have passed to StreamingResponse
                captured = {}

                def fake_sr(gen, **kwargs):
                    from fastapi.responses import StreamingResponse as RealSR
                    captured["media_type"] = kwargs.get("media_type", "")
                    # Return a real StreamingResponse driven by our instant generator
                    return RealSR(_instant_generator(), **kwargs)

                mock_sr.side_effect = fake_sr

                with client.stream("GET", f"/stream/{run_id}") as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers.get("content-type", "")
                    body = b"".join(resp.iter_bytes()).decode()
                    assert "done" in body
        finally:
            api_module._runs.pop(run_id, None)
            api_module._sse_queues.pop(run_id, None)

# ── _run_debate: failed run emits run_failed not verdict ──────────────────────

class TestRunDebateFailedRun:
    """
    When the debate graph produces a state with run_failed=True (all LLM
    calls failed), _run_debate must enqueue a 'run_failed' SSE event and
    must NOT enqueue a 'verdict' or 'confidence' event.
    """

    def _make_failed_state(self) -> GraphState:
        from datetime import datetime, timezone
        from app.graph.state import AgentCall
        return GraphState(
            ticker="FAIL",
            run_id="failed-run-id",
            evidence_pack=[],
            verdict=None,
            confidence=None,
            run_failed=True,
            run_failure_reasons=["Analyst: LLM call failed: 404"],
            trace=[
                AgentCall(
                    agent="Analyst",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    input_summary="ticker=FAIL",
                    output_summary="FAILED: LLM call failed: Error code: 404",
                ),
            ],
            fetch_errors=[],
        )

    def test_failed_run_emits_run_failed_event_not_verdict(self, client):
        """
        _run_debate must emit 'run_failed' and must NOT emit 'verdict' or
        'confidence' when final.run_failed is True.
        """
        import asyncio
        import app.api as api_module

        failed = self._make_failed_state()
        run_id = failed.run_id

        # Capture which SSE events are enqueued
        emitted_events: list[str] = []
        original_enqueue = api_module._enqueue

        def capturing_enqueue(loop, rid, event, data):
            if rid == run_id:
                emitted_events.append(event)
            original_enqueue(loop, rid, event, data)

        with patch("app.api.debate_graph") as mock_graph, \
             patch("app.api._enqueue", side_effect=capturing_enqueue), \
             patch("app.api.save_trace"):
            mock_graph.invoke.return_value = failed.model_dump()

            loop = asyncio.new_event_loop()
            try:
                api_module._run_debate(run_id, "FAIL", loop, user_id=None)
            finally:
                loop.close()

        assert "run_failed" in emitted_events,  "run_failed event must be emitted"
        assert "verdict"    not in emitted_events, "verdict must NOT be emitted on failure"
        assert "confidence" not in emitted_events, "confidence must NOT be emitted on failure"
        assert "done"       in emitted_events,  "done event must still be emitted"

    def test_live_stream_emits_evidence_and_debate_update(self):
        """When debate_graph.stream() yields node updates, SSE emits evidence, debate_update, and trace_entry live."""
        import asyncio
        import app.api as api_module

        final = _mock_final_state(ticker="TCS.NS", run_id="stream-live-run")
        chunks = [
            {"researcher": {"evidence_pack": final.evidence_pack, "trace": [final.trace[0]]}},
            {"optimist": {
                "bull_case": Argument(claims=["P/E is 28.5 (E1)"]),
                "trace": [final.trace[0], final.trace[1]],
            }},
            {"judge": {
                "verdict": final.verdict,
                "trace": final.trace[:3],
            }},
            {"confidence": {
                "confidence": final.confidence,
                "trace": final.trace,
            }},
        ]

        emitted: list[tuple[str, object]] = []

        def capturing_enqueue(loop, rid, event, data):
            if rid == final.run_id:
                emitted.append((event, data))

        with patch("app.api.debate_graph") as mock_graph, \
             patch("app.api._enqueue", side_effect=capturing_enqueue), \
             patch("app.api.save_trace"):
            mock_graph.stream.return_value = iter(chunks)

            loop = asyncio.new_event_loop()
            try:
                api_module._run_debate(final.run_id, "TCS.NS", loop, user_id=None)
            finally:
                loop.close()

        names = [e[0] for e in emitted]
        assert "evidence" in names
        assert "debate_update" in names
        assert names.count("trace_entry") == len(final.trace)
        assert "verdict" in names
        assert "confidence" in names
        assert names[-1] == "done"


# ── Fail fast on bad tickers ──────────────────────────────────────────────────

class TestTickerFailFast:
    """
    /analyze must reject unknown tickers with a clear message within seconds,
    BEFORE any agents (debate graph) are started.  The debate must never run
    for a symbol with no price history on NSE/BSE.
    """

    def test_rejects_unknown_ticker_immediately(self, client, tmp_path):
        """Empty price history → 400 with 'ticker not found or renamed' wording."""
        import time
        with patch("app.api.validate_ticker",
                   return_value=([], "Ticker not found or renamed on NSE/BSE: 'NOPE.NS'. The debate was not started.")), \
             patch("app.api._REQUIRE_AUTH", False), \
             patch("app.api.debate_graph") as mock_graph:
            start = time.perf_counter()
            resp = client.post("/analyze", json={"ticker": "NOPE"}, headers={})
            elapsed = time.perf_counter() - start

        assert resp.status_code == 400
        assert "ticker not found or renamed" in resp.json()["detail"].lower()
        assert "NOPE" in resp.json()["detail"]
        # The debate must NOT have started
        assert not mock_graph.invoke.called
        # The rejection itself must be fast (no agent work): well under 10 s
        assert elapsed < 10

    def test_rejects_bad_suffix_in_norm_step(self, client):
        """Unsupported suffixes like .L, .US, or .NE are rejected by normalize_ticker."""
        with patch("app.api._REQUIRE_AUTH", False), \
             patch("app.api.debate_graph") as mock_graph:
            resp = client.post("/analyze", json={"ticker": "RIL.L"})
        assert resp.status_code == 400
        assert ".NS" in resp.json()["detail"] and ".BO" in resp.json()["detail"]
        assert not mock_graph.invoke.called

    def test_rejects_ne_typo_and_index_symbols(self, client):
        """Only bare, .NS, and .BO symbols are accepted; .NE and ^NSEI are rejected."""
        with patch("app.api._REQUIRE_AUTH", False), \
             patch("app.api.debate_graph") as mock_graph:
            r1 = client.post("/analyze", json={"ticker": "RELIANCE.NE"})
            r2 = client.post("/analyze", json={"ticker": "^NSEI"})
        assert r1.status_code == 400
        assert r2.status_code == 400
        assert not mock_graph.invoke.called

    def test_validation_timeout_does_not_block_request(self, client):
        """
        A hung data source must not stall /analyze: the endpoint gives up
        after _VALIDATE_TIMEOUT_SEC and returns 503.
        """
        import time

        def _hung_validate(ticker):
            time.sleep(5)
            return ([{"close": 1.0}], None)

        with patch("app.api.validate_ticker", side_effect=_hung_validate), \
             patch("app.api._VALIDATE_TIMEOUT_SEC", 0.2), \
             patch("app.api._REQUIRE_AUTH", False), \
             patch("app.api.debate_graph") as mock_graph:
            start = time.perf_counter()
            resp = client.post("/analyze", json={"ticker": "RELIANCE"}, headers={})
            elapsed = time.perf_counter() - start

        assert resp.status_code == 503
        assert "too slow" in resp.json()["detail"]
        assert elapsed < 5
        assert not mock_graph.invoke.called

    def test_network_error_message_is_distinct(self, client):
        """
        An unreachable data source must NOT be reported as 'ticker not found'
        so users don't rename a perfectly valid symbol.
        """
        with patch("app.api.validate_ticker",
                   return_value=(
                       [],
                       "Could not validate ticker 'RELIANCE.NS': the exchange "
                       "data source is unreachable (ConnectionError). "
                       "Try again in a moment.",
                   )), \
             patch("app.api._REQUIRE_AUTH", False):
            resp = client.post("/analyze", json={"ticker": "RELIANCE"})

        assert resp.status_code == 400
        detail = resp.json()["detail"].lower()
        assert "unreachable" in detail
        assert "ticker not found" not in detail

    def test_bare_and_bse_tickers_normalise_before_validation(self, client):
        """RELIANCE -> RELIANCE.NS and RELIANCE.BO stays RELIANCE.BO."""
        captured: list[str] = []

        def _capture(ticker):
            captured.append(ticker)
            return ([{"close": 100.0}], None)

        with patch("app.api.validate_ticker", side_effect=_capture), \
             patch("app.api._REQUIRE_AUTH", False), \
             patch("app.api.debate_graph") as mock_graph:
            mock_graph.invoke.return_value = _mock_final_state(ticker="RELIANCE.NS").model_dump()
            r1 = client.post("/analyze", json={"ticker": "reliance"})
            mock_graph.invoke.return_value = _mock_final_state(ticker="RELIANCE.BO").model_dump()
            r2 = client.post("/analyze", json={"ticker": "reliance.bo"})

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert captured == ["RELIANCE.NS", "RELIANCE.BO"]


# ── Phase 4: GET /verdict/{run_id} and GET /evidence/{run_id} ─────────────────

class TestGetVerdict:
    """
    Tests for the GET /verdict/{run_id} endpoint added in Phase 4.
    All debate graph execution is mocked — no real LLM or network calls.
    """

    def _insert_trace(self, client, uid, run_id, state) -> None:
        """Helper: persist a completed state to the traces table."""
        import sqlite3, datetime
        import app.auth as auth_mod
        state_json = state.model_dump_json()
        with sqlite3.connect(auth_mod.DB_PATH) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO traces
                   (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (run_id, uid, state.ticker,
                 state.verdict.verdict if state.verdict else None,
                 state_json,
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

    def _register(self, client, email="verdict@test.com"):
        import datetime
        import jwt as pyjwt, app.auth as auth_mod
        client.post("/auth/register",
                    json={"email": email, "name": "V", "password": "verdpass1"})
        resp = client.post("/auth/login",
                           json={"email": email, "password": "verdpass1"})
        token = resp.json()["access_token"]
        uid = pyjwt.decode(token, auth_mod.SECRET_KEY, algorithms=["HS256"])["id"]
        return {"Authorization": f"Bearer {token}"}, uid

    def test_returns_401_without_token(self, client):
        resp = client.get("/verdict/any-run-id")
        assert resp.status_code == 401

    def test_returns_404_for_unknown_run(self, client):
        headers, _ = self._register(client, "v404@test.com")
        resp = client.get("/verdict/nonexistent-run", headers=headers)
        assert resp.status_code == 404

    def test_returns_verdict_for_completed_run(self, client):
        import datetime, app.api as api_module
        headers, uid = self._register(client, "vdone@test.com")
        final = _mock_final_state(ticker="AAPL", run_id="verdict-done-1")
        api_module._runs["verdict-done-1"] = final
        self._insert_trace(client, uid, "verdict-done-1", final)

        resp = client.get("/verdict/verdict-done-1", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] == "HOLD"
        assert data["run_failed"] is False
        assert isinstance(data["bull_points"], list)
        assert isinstance(data["bear_points"], list)
        assert isinstance(data["key_risks"], list)
        assert data["confidence_breakdown"] is not None
        assert 0 <= data["confidence_breakdown"]["score"] <= 100
        api_module._runs.pop("verdict-done-1", None)

    def test_returns_run_failed_true_when_no_verdict(self, client):
        """run_failed=True state → verdict endpoint returns run_failed=True, verdict=null."""
        import datetime, app.api as api_module
        from app.graph.state import AgentCall
        headers, uid = self._register(client, "vfail@test.com")

        failed_state = GraphState(
            ticker="FAIL", run_id="verdict-fail-1",
            evidence_pack=[], verdict=None, confidence=None,
            run_failed=True,
            run_failure_reasons=["Judge: LLM call failed: 503"],
            trace=[AgentCall(
                agent="Judge",
                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                input_summary="ticker=FAIL",
                output_summary="FAILED: LLM call failed: 503",
            )],
        )
        api_module._runs["verdict-fail-1"] = failed_state
        self._insert_trace(client, uid, "verdict-fail-1", failed_state)

        resp = client.get("/verdict/verdict-fail-1", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_failed"] is True
        assert data["verdict"] is None
        assert data["confidence_breakdown"] is None
        assert len(data["run_failure_reasons"]) >= 1
        api_module._runs.pop("verdict-fail-1", None)

    def test_returns_202_while_running(self, client):
        import app.api as api_module, app.auth as auth_mod
        import sqlite3, datetime
        headers, uid = self._register(client, "vrunning@test.com")

        fake_id = "verdict-running-1"
        api_module._runs[fake_id] = None  # None = still running
        # Insert placeholder trace so ownership check passes
        with sqlite3.connect(auth_mod.DB_PATH) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO traces
                   (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (fake_id, uid, "TEST", None,
                 json.dumps({"ticker": "TEST", "run_id": fake_id,
                             "trace": [], "fetch_errors": []}),
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

        resp = client.get(f"/verdict/{fake_id}", headers=headers)
        assert resp.status_code == 202
        api_module._runs.pop(fake_id, None)


class TestGetEvidence:
    """
    Tests for the GET /evidence/{run_id} endpoint added in Phase 4.
    """

    def _insert_trace(self, client, uid, run_id, state) -> None:
        import sqlite3, datetime
        import app.auth as auth_mod
        state_json = state.model_dump_json()
        with sqlite3.connect(auth_mod.DB_PATH) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO traces
                   (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (run_id, uid, state.ticker,
                 state.verdict.verdict if state.verdict else None,
                 state_json,
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

    def _register(self, client, email="evidence@test.com"):
        import jwt as pyjwt, app.auth as auth_mod
        client.post("/auth/register",
                    json={"email": email, "name": "E", "password": "evdpass12"})
        resp = client.post("/auth/login",
                           json={"email": email, "password": "evdpass12"})
        token = resp.json()["access_token"]
        uid = pyjwt.decode(token, auth_mod.SECRET_KEY, algorithms=["HS256"])["id"]
        return {"Authorization": f"Bearer {token}"}, uid

    def test_returns_401_without_token(self, client):
        resp = client.get("/evidence/any-run-id")
        assert resp.status_code == 401

    def test_returns_404_for_unknown_run(self, client):
        headers, _ = self._register(client, "ev404@test.com")
        resp = client.get("/evidence/nonexistent-run", headers=headers)
        assert resp.status_code == 404

    def test_returns_evidence_pack_for_completed_run(self, client):
        import app.api as api_module
        headers, uid = self._register(client, "evdone@test.com")
        final = _mock_final_state(ticker="TCS.NS", run_id="evidence-done-1")
        api_module._runs["evidence-done-1"] = final
        self._insert_trace(client, uid, "evidence-done-1", final)

        resp = client.get("/evidence/evidence-done-1", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == "evidence-done-1"
        assert data["ticker"] == "TCS.NS"
        assert isinstance(data["evidence"], list)
        assert len(data["evidence"]) >= 1
        # Each item must have the core Evidence fields
        item = data["evidence"][0]
        assert "id" in item
        assert "type" in item
        assert "source" in item
        assert "value_or_text" in item
        assert isinstance(data["fetch_errors"], list)
        api_module._runs.pop("evidence-done-1", None)

    def test_evidence_ids_are_sequential(self, client):
        """Evidence IDs in the response must follow E1, E2, ... format."""
        import app.api as api_module
        from datetime import date as _date
        headers, uid = self._register(client, "evids@test.com")

        # Build a state with 3 evidence items
        pack = [
            Evidence(id=f"E{i}", type="fundamental", source="yf",
                     date=_date.today(), value_or_text=float(i * 10),
                     description=f"Item {i}")
            for i in range(1, 4)
        ]
        from app.graph.state import AgentCall
        import datetime
        state = GraphState(
            ticker="MSFT", run_id="evidence-ids-1",
            evidence_pack=pack, verdict=None,
            trace=[], fetch_errors=[],
        )
        api_module._runs["evidence-ids-1"] = state
        self._insert_trace(client, uid, "evidence-ids-1", state)

        resp = client.get("/evidence/evidence-ids-1", headers=headers)
        assert resp.status_code == 200
        ids = [e["id"] for e in resp.json()["evidence"]]
        assert ids == ["E1", "E2", "E3"]
        api_module._runs.pop("evidence-ids-1", None)

    def test_fetch_errors_included_in_response(self, client):
        """fetch_errors from the run must appear in the evidence response."""
        import app.api as api_module
        headers, uid = self._register(client, "everr@test.com")
        final = _mock_final_state(ticker="AAPL", run_id="evidence-err-1")
        api_module._runs["evidence-err-1"] = final
        self._insert_trace(client, uid, "evidence-err-1", final)

        resp = client.get("/evidence/evidence-err-1", headers=headers)
        assert resp.status_code == 200
        # _mock_final_state includes fetch_errors=["EDGAR timeout"]
        assert "EDGAR timeout" in resp.json()["fetch_errors"]
        api_module._runs.pop("evidence-err-1", None)
