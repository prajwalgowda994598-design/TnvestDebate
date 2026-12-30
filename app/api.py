"""
app/api.py
----------
FastAPI application.

Endpoints
---------
POST /auth/register    — Create email/password account → JWT
POST /auth/login       — Sign in with email/password → JWT
POST /auth/google      — Verify Google id_token → JWT  (needs GOOGLE_CLIENT_ID in .env)
GET  /auth/me          — Return current user profile
GET  /auth/config      — Public config (google_client_id)

POST /analyze          — Start a debate run. Returns run_id.
GET  /traces           — List current user's past runs (requires auth).
GET  /trace/{run_id}   — Full stored state for a completed run (requires auth; 404 for other users).
GET  /stream/{run_id}  — SSE stream: trace_entry / verdict / confidence / error / done

GET  /market/today     — Today's market snapshot (Phase B)
GET  /market/listings  — New listings (Phase B)
GET  /investors        — Top investors (Phase B)

Design notes
------------
- REQUIRE_AUTH (env, default true): /analyze, /traces, /trace/{id} all require a Bearer JWT.
  Set REQUIRE_AUTH=false in .env to allow anonymous /analyze calls during local development.
  /traces and /trace/{id} always require auth regardless of this flag.
- Completed runs are persisted to SQLite (traces table) and loaded on GET /trace/{id}.
- CORS origin list is read from FRONTEND_ORIGIN env var; falls back to ["*"] for local dev.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import AsyncGenerator, Optional

from dotenv import load_dotenv

load_dotenv()  # must run before importing app.auth, which reads env at import time

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.auth import (
    current_user,
    get_trace_by_id,
    get_traces,
    init_db,
    router as auth_router,
    save_trace,
)
from app.graph.state import GraphState
from app.graph.workflow import debate_graph
from app.tools.market import get_market_today
from app.tools.market_data import fetch_fundamentals, normalize_ticker, validate_ticker
from app.tools.chart_data import fetch_chart_history
from app.tools.risk_analyzer import compute_risk_metrics
from app.verify.source_audit import audit_evidence
from app.debate_replay import build_replay
from app.project_chatbot import get_chatbot
from app.tools.listings import get_listings, get_investors
import app.scheduler as _scheduler_mod

# Resolve the frontend directory relative to this file so it works regardless
# of the working directory the server is started from.
_FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# REQUIRE_AUTH defaults to true — /analyze requires a signed-in user.
# Set REQUIRE_AUTH=false in .env only for local dev / smoke testing without a token.
_REQUIRE_AUTH: bool = os.getenv("REQUIRE_AUTH", "true").lower() != "false"

# Max seconds /analyze will wait for the pre-run ticker validation.
# Bounded so a hung exchange data source cannot stall the API event loop.
_VALIDATE_TIMEOUT_SEC: float = float(os.getenv("TICKER_VALIDATE_TIMEOUT_SEC", "20"))

# CORS: allow a specific origin in production, everything locally.
_frontend_origin = os.getenv("FRONTEND_ORIGIN", "").strip()
_CORS_ORIGINS: list[str] = [_frontend_origin] if _frontend_origin else ["*"]

log = logging.getLogger(__name__)

@asynccontextmanager
async def _lifespan(application: FastAPI):
    """
    FastAPI lifespan handler — replaces the deprecated on_event decorators.
    Code before `yield` runs on startup; code after runs on shutdown.
    """
    init_db()
    _scheduler_mod.start()
    yield
    _scheduler_mod.stop()


app = FastAPI(
    title="InvestDebate API",
    description=(
        "Multi-agent investment debate system. "
        "Educational software only — NOT financial advice."
    ),
    version="0.1.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register auth routes: /auth/register, /auth/login, /auth/google, /auth/me, /auth/config
app.include_router(auth_router)


# ── In-memory run store ────────────────────────────────────────────────────────
# Maps run_id → completed GraphState (None while running).
# Runs are also persisted to SQLite so they survive a server restart.
_runs: dict[str, GraphState | None] = {}
_run_lock = threading.Lock()

# SSE queues: run_id → asyncio.Queue of SSE event strings
_sse_queues: dict[str, asyncio.Queue] = {}

_executor = ThreadPoolExecutor(max_workers=4)


# ── Schemas ────────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    """Request body for POST /analyze."""

    ticker: str = "HDFCBANK"

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"ticker": "HDFCBANK"},
                {"ticker": "TCS"},
                {"ticker": "INFY"},
            ]
        }
    }


class AnalyzeResponse(BaseModel):
    """Immediate response from POST /analyze.  Connect to /stream/{run_id} for live events."""

    run_id: str
    ticker: str
    user: Optional[str] = None   # email of the requesting user, if authenticated
    message: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "run_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                    "ticker": "HDFCBANK",
                    "user": "alice@example.com",
                    "message": "Debate started. Connect to /stream/{run_id} for live updates.",
                }
            ]
        }
    }


# ── SSE helpers ────────────────────────────────────────────────────────────────

def _sse(event: str, data: dict | list | str) -> str:
    """Format a single SSE message."""
    payload = json.dumps(data) if not isinstance(data, str) else data
    return f"event: {event}\ndata: {payload}\n\n"


def _is_done_event(message: str) -> bool:
    return message.startswith("event: done\n")


def _enqueue(loop: asyncio.AbstractEventLoop, run_id: str, event: str, data) -> None:
    """Thread-safe: put an SSE message onto the queue from a worker thread."""
    q = _sse_queues.get(run_id)
    if q is not None and not loop.is_closed():
        try:
            loop.call_soon_threadsafe(q.put_nowait, _sse(event, data))
        except RuntimeError:
            # Loop closed between the is_closed() check and the call — ignore.
            pass


# ── Background runner ──────────────────────────────────────────────────────────

def _serialize_evidence(items: list) -> list[dict]:
    """Convert Evidence Pydantic models or dicts into JSON-safe dicts."""
    out: list[dict] = []
    for ev in items or []:
        if hasattr(ev, "model_dump"):
            out.append(ev.model_dump(mode="json"))
        elif isinstance(ev, dict):
            d = dict(ev)
            if hasattr(d.get("date"), "isoformat"):
                d["date"] = d["date"].isoformat()
            out.append(d)
    return out


def _serialize_debate_update(update: dict) -> dict:
    """Extract human-readable debate/analysis payloads from a node state update."""
    payload: dict = {}
    for key in ("analyst_brief", "bull_case", "bear_case"):
        val = update.get(key)
        if val is not None:
            payload[key] = val.model_dump(mode="json") if hasattr(val, "model_dump") else val
    if update.get("technicals") is not None:
        payload["technicals"] = update["technicals"]
    # ChartReader structured output — emitted alongside the text summary
    if update.get("indicators_snapshot"):
        payload["indicators_snapshot"] = update["indicators_snapshot"]
    if update.get("sparkline_prices"):
        payload["sparkline_prices"] = update["sparkline_prices"]
    return payload


def _run_debate(
    run_id: str,
    ticker: str,
    loop: asyncio.AbstractEventLoop,
    user_id: Optional[int],
) -> None:
    """
    Execute the full debate graph in a worker thread.
    Streams live SSE events as each LangGraph node finishes (with invoke fallback
    when mocked in tests), then persists the completed run to SQLite.
    """
    import time
    run_start = time.perf_counter()
    initial = GraphState(ticker=ticker, run_id=run_id)

    try:
        state_dict = initial.model_dump()
        emitted_trace = 0
        emitted_evidence_ids: set[str] = set()
        used_stream = False

        if hasattr(debate_graph, "stream"):
            for chunk in debate_graph.stream(initial, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue
                used_stream = True
                for _node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    state_dict.update(update)

                    # Stream any newly collected evidence items immediately
                    if "evidence_pack" in update and update["evidence_pack"]:
                        serialized_ev = _serialize_evidence(update["evidence_pack"])
                        new_ev = [
                            e for e in serialized_ev
                            if e.get("id") and e["id"] not in emitted_evidence_ids
                        ]
                        if new_ev:
                            emitted_evidence_ids.update(e["id"] for e in new_ev)
                            _enqueue(loop, run_id, "evidence", new_ev)

                    # Stream structured debate/analyst payloads as nodes produce them
                    debate_payload = _serialize_debate_update(update)
                    if debate_payload:
                        _enqueue(loop, run_id, "debate_update", debate_payload)

                    # Stream only new trace entries appended by this node
                    trace_list = update.get("trace") or []
                    if len(trace_list) > emitted_trace:
                        for entry in trace_list[emitted_trace:]:
                            entry_data = (
                                entry.model_dump(mode="json")
                                if hasattr(entry, "model_dump")
                                else entry
                            )
                            _enqueue(loop, run_id, "trace_entry", entry_data)
                        emitted_trace = len(trace_list)

        if not used_stream:
            result_dict = debate_graph.invoke(initial)
            final = (
                GraphState(**result_dict)
                if isinstance(result_dict, dict)
                else result_dict
            )
        else:
            final = GraphState(**state_dict)

        # Persist to SQLite before pushing terminal SSE events so that a reload
        # after the stream closes still finds the trace.
        verdict_label = final.verdict.verdict if final.verdict else None
        save_trace(
            run_id=run_id,
            ticker=ticker,
            verdict=verdict_label,
            state_json=final.model_dump_json(),
            user_id=user_id,
        )

        # Store in memory for fast /trace/{run_id} access during this session
        with _run_lock:
            _runs[run_id] = final

        # If invoke() fallback ran (e.g. mocked graph in tests), replay events now
        if not used_stream:
            if final.evidence_pack:
                _enqueue(loop, run_id, "evidence", _serialize_evidence(final.evidence_pack))
            debate_payload = _serialize_debate_update({
                "analyst_brief": final.analyst_brief,
                "technicals": final.technicals,
                "bull_case": final.bull_case,
                "bear_case": final.bear_case,
            })
            if debate_payload:
                _enqueue(loop, run_id, "debate_update", debate_payload)
            for entry in final.trace:
                _enqueue(loop, run_id, "trace_entry", entry.model_dump())

        if final.run_failed:
            # Always emit the run_failed banner so the UI shows the error state.
            _enqueue(loop, run_id, "run_failed", {
                "reasons": final.run_failure_reasons,
            })
            # If a fallback verdict was synthesised (partial debate), still emit it
            # so the UI can show debate arguments and the HOLD fallback card.
            if final.verdict:
                _enqueue(loop, run_id, "verdict", final.verdict.model_dump())
                _enqueue(loop, run_id, "partial_debate", {
                    "failed_agents": [
                        e.agent for e in final.trace
                        if e.output_summary.startswith("FAILED")
                    ],
                })
        else:
            if final.verdict:
                _enqueue(loop, run_id, "verdict", final.verdict.model_dump())
            if final.confidence:
                _enqueue(loop, run_id, "confidence", final.confidence.model_dump())
            # If some agents failed but we have a verdict, emit partial_debate
            if final.failed_agents:
                _enqueue(loop, run_id, "partial_debate", {
                    "failed_agents": final.failed_agents,
                })

        if final.fetch_errors:
            _enqueue(loop, run_id, "error", final.fetch_errors)

    except Exception as exc:
        log.exception("Debate run %s failed: %s", run_id, exc)
        # Emit run_failed (not a generic error) so the UI shows the right state
        _enqueue(loop, run_id, "run_failed", {
            "reasons": [f"Internal server error: {exc}"],
        })

    finally:
        total_elapsed = time.perf_counter() - run_start
        print(f"[timing] Total run ({ticker}): {total_elapsed:.1f}s")
        _enqueue(loop, run_id, "done", "done")


# ── Routes ─────────────────────────────────────────────────────────────────────

def _analyze_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(HTTPBearer(auto_error=False)),
) -> Optional[dict]:
    """
    Dependency for /analyze.
    When REQUIRE_AUTH=true (the default): behaves like current_user — raises 401
    if no valid token is present.
    When REQUIRE_AUTH=false: token is optional; returns None for anonymous callers.

    Defined as a module-level function so FastAPI registers it correctly at
    import time regardless of the _REQUIRE_AUTH flag value.
    """
    if creds is None:
        if _REQUIRE_AUTH:
            raise HTTPException(status_code=401, detail="Not authenticated")
        return None
    # Token present — always verify it, even when REQUIRE_AUTH=false
    from app.auth import _decode_token
    return _decode_token(creds.credentials)


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Start a debate run",
    description=(
        "Validate the ticker on NSE/BSE, then launch a multi-agent debate workflow "
        "in the background. Returns a `run_id` immediately — connect to "
        "`GET /stream/{run_id}` to receive live SSE events as each agent finishes.\n\n"
        "Requires a Bearer JWT by default. Set `REQUIRE_AUTH=false` in `.env` to allow "
        "anonymous calls during local development."
    ),
    tags=["debate"],
)
async def analyze(
    req: AnalyzeRequest,
    user: Optional[dict] = Depends(_analyze_user),
) -> AnalyzeResponse:
    try:
        ticker = normalize_ticker(req.ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Fail fast: verify the ticker exists on NSE/BSE *before* starting any
    # agents.  This is a small 30-day price-history check (seconds); a hung
    # data source is bounded by _VALIDATE_TIMEOUT_SEC so the request never
    # waits, and a bad symbol is rejected here — the debate never starts.
    try:
        val_rows, val_err = await asyncio.wait_for(
            asyncio.to_thread(validate_ticker, ticker),
            timeout=_VALIDATE_TIMEOUT_SEC,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Could not validate ticker '{ticker}' within "
                f"{_VALIDATE_TIMEOUT_SEC}s — the exchange data source is too "
                "slow right now. Try again shortly."
            ),
        )
    if val_err:
        raise HTTPException(status_code=400, detail=val_err)
    if not val_rows:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Ticker not found or renamed on NSE/BSE: '{ticker}'. "
                "The debate was not started."
            ),
        )

    # Extract user_id so the run can be saved against the owner.
    user_id: Optional[int] = user["id"] if user else None
    user_email: Optional[str] = user["sub"] if user else None

    state = GraphState(ticker=ticker)
    run_id = state.run_id

    with _run_lock:
        _runs[run_id] = None
    _sse_queues[run_id] = asyncio.Queue()

    loop = asyncio.get_running_loop()
    loop.run_in_executor(_executor, _run_debate, run_id, ticker, loop, user_id)

    return AnalyzeResponse(
        run_id=run_id,
        ticker=ticker,
        user=user_email,
        message="Debate started. Connect to /stream/{run_id} for live updates.",
    )


@app.get(
    "/traces",
    summary="List past runs",
    description=(
        "Return a summary list of the authenticated user's past debate runs, newest first. "
        "Each item contains `id`, `ticker`, `verdict`, and `created_at`. "
        "Always requires a valid Bearer JWT."
    ),
    tags=["traces"],
)
async def list_traces(user: dict = Depends(current_user)) -> list[dict]:
    return get_traces(user["id"])


@app.get(
    "/trace/{run_id}",
    summary="Get full run state",
    description=(
        "Return the complete `GraphState` JSON for a finished debate run.\n\n"
        "- **202** — run is still in progress.\n"
        "- **404** — run not found, or belongs to a different user (intentionally "
        "indistinguishable to prevent `run_id` enumeration).\n\n"
        "Always requires a valid Bearer JWT."
    ),
    tags=["traces"],
)
async def get_trace(
    run_id: str,
    user: dict = Depends(current_user),
) -> dict:
    # Check the in-memory store first (run still live in this session)
    with _run_lock:
        in_memory = _runs.get(run_id, "ABSENT")

    if in_memory == "ABSENT":
        # Not in memory — try the persistent store
        row = get_trace_by_id(run_id, user["id"])
        if row is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        return json.loads(row["state_json"])

    if in_memory is None:
        raise HTTPException(status_code=202, detail="Run is still in progress")

    # In memory and complete — verify ownership before returning
    row = get_trace_by_id(run_id, user["id"])
    if row is None:
        raise HTTPException(status_code=404, detail="Trace not found")

    return in_memory.model_dump()


@app.get(
    "/stream/{run_id}",
    summary="SSE stream for a debate run",
    description=(
        "Open a **Server-Sent Events** stream that delivers live updates as each "
        "LangGraph agent finishes.\n\n"
        "**No auth required** — the `run_id` UUID is itself the secret.\n\n"
        "Event types emitted (in order):\n"
        "| Event | Description |\n"
        "|-------|-------------|\n"
        "| `trace_entry` | One agent step completed |\n"
        "| `evidence` | New evidence items collected |\n"
        "| `debate_update` | Bull/bear/analyst structured output |\n"
        "| `verdict` | Final BUY / HOLD / AVOID decision |\n"
        "| `confidence` | Confidence score breakdown |\n"
        "| `partial_debate` | Some agents failed but a verdict exists |\n"
        "| `run_failed` | All agents failed; no reliable verdict |\n"
        "| `error` | Non-fatal data-fetch warnings |\n"
        "| `done` | Stream is complete |\n\n"
        "If you connect *after* the debate has finished the server replays the full "
        "final state as a burst before emitting `done`."
    ),
    tags=["debate"],
    response_class=StreamingResponse,
)
async def stream(run_id: str) -> StreamingResponse:
    with _run_lock:
        final_state = _runs.get(run_id, "ABSENT")

    if final_state == "ABSENT":
        # Not in memory at all — try SQLite for completed runs
        row = None
        try:
            from app.auth import get_trace_by_id as _gtbi
            # Anonymous replay: check without user filtering (run_id is secret)
            import sqlite3
            from app.auth import DB_PATH
            with sqlite3.connect(DB_PATH) as _conn:
                _row = _conn.execute(
                    "SELECT state_json FROM traces WHERE id = ?", (run_id,)
                ).fetchone()
            if _row:
                row = _row[0]
        except Exception:
            pass
        if row is None:
            raise HTTPException(status_code=404, detail="run_id not found")
        # Replay from persisted state
        try:
            final_state = GraphState(**json.loads(row))
        except Exception:
            raise HTTPException(status_code=404, detail="run_id not found")

    q = _sse_queues.get(run_id)

    # ── Live path: run in progress or queue still open ─────────────────────────
    if q is not None and final_state is None:
        # Still running — stream from queue
        async def live_generator() -> AsyncGenerator[str, None]:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=120.0)
                    yield msg
                    if _is_done_event(msg):
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            live_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Also live: run in progress, queue present, state not yet set ───────────
    if q is not None and not isinstance(final_state, GraphState):
        async def queue_generator() -> AsyncGenerator[str, None]:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=120.0)
                    yield msg
                    if _is_done_event(msg):
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            queue_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Replay path: run already complete, no live queue ──────────────────────
    # Build the full replay burst from the completed GraphState synchronously,
    # then yield it all at once so the client sees the complete picture.
    if isinstance(final_state, GraphState):
        replay_msgs: list[str] = []

        if final_state.evidence_pack:
            replay_msgs.append(_sse("evidence", _serialize_evidence(final_state.evidence_pack)))

        debate_payload = _serialize_debate_update({
            "analyst_brief":      final_state.analyst_brief,
            "technicals":         final_state.technicals,
            "indicators_snapshot": final_state.indicators_snapshot,
            "sparkline_prices":   final_state.sparkline_prices,
            "bull_case":          final_state.bull_case,
            "bear_case":          final_state.bear_case,
        })
        if debate_payload:
            replay_msgs.append(_sse("debate_update", debate_payload))

        for entry in final_state.trace:
            replay_msgs.append(_sse("trace_entry", entry.model_dump(mode="json")))

        if final_state.run_failed:
            replay_msgs.append(_sse("run_failed", {"reasons": final_state.run_failure_reasons}))
        else:
            if final_state.verdict:
                replay_msgs.append(_sse("verdict", final_state.verdict.model_dump()))
            if final_state.confidence:
                replay_msgs.append(_sse("confidence", final_state.confidence.model_dump()))
            if final_state.failed_agents:
                replay_msgs.append(_sse("partial_debate", {"failed_agents": final_state.failed_agents}))

        if final_state.fetch_errors:
            replay_msgs.append(_sse("error", final_state.fetch_errors))

        replay_msgs.append(_sse("done", "done"))

        async def replay_generator() -> AsyncGenerator[str, None]:
            for msg in replay_msgs:
                yield msg

        return StreamingResponse(
            replay_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Fallback: run is in-progress via queue
    if q is not None:
        async def fallback_live_gen() -> AsyncGenerator[str, None]:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=120.0)
                    yield msg
                    if _is_done_event(msg):
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            fallback_live_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    raise HTTPException(status_code=404, detail="run_id not found")


# ── Phase 4 convenience endpoints ─────────────────────────────────────────────
# These are thin projections of the data already in /trace/{run_id}.
# They share the same auth + ownership model and the same in-memory + SQLite
# lookup chain, returning specific slices of the completed state.


def _load_state(run_id: str, user: dict) -> GraphState:
    """
    Shared helper: resolve run_id → GraphState for the calling user.

    Raises HTTPException:
      404 — run not found, not completed, or owned by another user
      202 — run is still in progress
    """
    with _run_lock:
        in_memory = _runs.get(run_id, "ABSENT")

    if in_memory == "ABSENT":
        row = get_trace_by_id(run_id, user["id"])
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        try:
            return GraphState(**json.loads(row["state_json"]))
        except Exception:
            raise HTTPException(status_code=404, detail="Run state could not be parsed")

    if in_memory is None:
        raise HTTPException(status_code=202, detail="Run is still in progress")

    if get_trace_by_id(run_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail="Run not found")

    return in_memory


@app.get(
    "/verdict/{run_id}",
    summary="Get verdict and debate summary",
    description=(
        "Return a lightweight slice of the completed run containing the verdict, "
        "confidence breakdown, and key bull/bear points.\n\n"
        "Response fields: `run_id`, `ticker`, `verdict` (`BUY` / `HOLD` / `AVOID` / `null`), "
        "`confidence_breakdown`, `bull_points`, `bear_points`, `key_risks`, "
        "`run_failed`, `run_failure_reasons`.\n\n"
        "- **202** — run still in progress.\n"
        "- **404** — not found or belongs to another user."
    ),
    tags=["traces"],
)
async def get_verdict(
    run_id: str,
    user: dict = Depends(current_user),
) -> dict:
    state = _load_state(run_id, user)

    if state.verdict is None:
        # Truly no verdict and no fallback — total failure
        return {
            "run_id":               run_id,
            "ticker":               state.ticker,
            "verdict":              None,
            "confidence_breakdown": None,
            "bull_points":          [],
            "bear_points":          [],
            "key_risks":            [],
            "run_failed":           True,
            "run_failure_reasons":  state.run_failure_reasons,
        }

    if state.run_failed:
        # Partial run — fallback verdict exists (e.g. HOLD from rate-limited Judge)
        return {
            "run_id":               run_id,
            "ticker":               state.ticker,
            "verdict":              state.verdict.verdict,
            "confidence_breakdown": None,
            "bull_points":          state.verdict.bull_points,
            "bear_points":          state.verdict.bear_points,
            "key_risks":            state.verdict.key_risks,
            "run_failed":           True,
            "run_failure_reasons":  state.run_failure_reasons,
        }

    return {
        "run_id":  run_id,
        "ticker":  state.ticker,
        "verdict": state.verdict.verdict,
        "confidence_breakdown": (
            state.confidence.model_dump() if state.confidence else None
        ),
        "bull_points":         state.verdict.bull_points,
        "bear_points":         state.verdict.bear_points,
        "key_risks":           state.verdict.key_risks,
        "run_failed":          False,
        "run_failure_reasons": [],
    }


@app.get(
    "/evidence/{run_id}",
    summary="Get evidence pack",
    description=(
        "Return every evidence item collected during the debate: news articles, "
        "filings, analyst reports, and financial metrics.\n\n"
        "Response: `{run_id, ticker, evidence: […], fetch_errors: […]}`\n\n"
        "- **202** — run still in progress.\n"
        "- **404** — not found or belongs to another user."
    ),
    tags=["traces"],
)
async def get_evidence(
    run_id: str,
    user: dict = Depends(current_user),
) -> dict:
    state = _load_state(run_id, user)

    return {
        "run_id":       run_id,
        "ticker":       state.ticker,
        "evidence":     _serialize_evidence(state.evidence_pack),
        "fetch_errors": state.fetch_errors,
    }


@app.get(
    "/verification/{run_id}",
    summary="Audit sources and freshness of a run's evidence",
    description=(
        "Group the run's evidence by source, bucket each item by age "
        "(recent / aging / stale; fundamentals are `as_of_unknown` because they are "
        "stamped with the fetch date) and list factual notes.\n\n"
        "- **202** — run still in progress.\n"
        "- **404** — not found or belongs to another user."
    ),
    tags=["traces"],
)
async def get_verification(
    run_id: str,
    user: dict = Depends(current_user),
) -> dict:
    state = _load_state(run_id, user)
    return {"run_id": run_id, "ticker": state.ticker, **audit_evidence(state.evidence_pack)}


@app.get(
    "/api/debate/{run_id}",
    summary="Debate replay for a finished run",
    description=(
        "Return the stored debate as two rounds (opening claims, then rebuttals) plus the "
        "Judge's verdict and reasoning, with every cited evidence ID checked against the "
        "run's evidence pack. A replay of saved output, not a live feed.\n\n"
        "- **202** — run still in progress.\n"
        "- **404** — not found or belongs to another user."
    ),
    tags=["traces"],
)
async def get_debate_replay(
    run_id: str,
    user: dict = Depends(current_user),
) -> dict:
    return build_replay(_load_state(run_id, user))


@app.get(
    "/api/chart/{ticker}",
    summary="OHLCV chart history",
    description=(
        "Return Open/High/Low/Close/Volume (OHLCV) price history for an Indian "
        "NSE/BSE ticker using yfinance.\n\n"
        "**Query parameters**\n"
        "- `range` — lookback window: `1W`, `1M`, `3M` (default), `6M`, `1Y`, `3Y`, `5Y`\n"
        "- `interval` — bar size: `1d` (default), `1wk`, `1mo`\n\n"
        "Data is cached in-process for a short period. Never uses synthetic/sample prices."
    ),
    tags=["market"],
)
async def chart_history(
    ticker: str,
    range: str = "3M",
    interval: str = "1d",
    user: dict = Depends(current_user),
) -> dict:
    try:
        normalized = normalize_ticker(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        result = await asyncio.to_thread(
            fetch_chart_history,
            normalized,
            range,
            interval,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return result


@app.get(
    "/api/risk/{ticker}",
    summary="Risk metrics",
    description=(
        "Volatility, drawdown, Sharpe, Sortino, 95% VaR and a leverage/liquidity "
        "health score from 1 year of daily closes plus yfinance fundamentals. "
        "Educational heuristics, not advice."
    ),
    tags=["market"],
)
async def risk_analysis(
    ticker: str,
    user: dict = Depends(current_user),
) -> dict:
    try:
        normalized = normalize_ticker(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        chart = await asyncio.to_thread(fetch_chart_history, normalized, "1Y", "1d")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    fundamentals, _errors = await asyncio.to_thread(fetch_fundamentals, normalized)
    try:
        metrics = compute_risk_metrics([bar["close"] for bar in chart["data"]], fundamentals)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"ticker": normalized, **metrics}


@app.get(
    "/market/today",
    summary="Today's market snapshot",
    description=(
        "Return current price/change data for the 20-ticker watchlist. "
        "Attempts a live yfinance fetch; on failure falls back to the last saved "
        "snapshot and sets `stale: true` in the response. "
        "No authentication required — market data is public."
    ),
    tags=["market"],
)
async def market_today() -> dict:
    return get_market_today()


@app.get(
    "/market/listings",
    summary="New market listings",
    description=(
        "Return new NSE/BSE listings from `data/listings.json`. "
        "This file is hand-maintained — see the file header for update instructions. "
        "No authentication required."
    ),
    tags=["market"],
)
async def market_listings() -> dict:
    return get_listings()


@app.get(
    "/investors",
    summary="Top investor holdings",
    description=(
        "Return curated top-investor portfolio data from `data/investors.json`. "
        "Hand-maintained file. No authentication required."
    ),
    tags=["market"],
)
async def investors() -> dict:
    return get_investors()


class ChatRequest(BaseModel):
    """Request body for POST /api/chat."""

    question: str = ""
    clear_history: bool = False


@app.post(
    "/api/chat",
    summary="Ask the project chatbot",
    description=(
        "Answer a question about the InvestDebate codebase using retrieval over "
        "the project's source and docs. Conversation history is kept per user. "
        "Send `clear_history: true` to reset it."
    ),
    tags=["chat"],
)
async def chat(req: ChatRequest, user: dict = Depends(current_user)) -> dict:
    chatbot = get_chatbot()
    if req.clear_history:
        chatbot.clear_history(user["id"])
        if not req.question.strip():
            return {"cleared": True}
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    # answer() indexes on first use and makes a blocking LLM call.
    result = await asyncio.to_thread(chatbot.answer, question, user["id"])
    return {**result, "conversation_id": f"conv_{user['id']}"}


@app.get(
    "/api/chat/history",
    summary="Project chatbot conversation history",
    tags=["chat"],
)
async def chat_history(user: dict = Depends(current_user)) -> dict:
    return {
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp.isoformat() if m.timestamp else None,
            }
            for m in get_chatbot().get_history(user["id"])
        ],
    }


@app.get(
    "/health",
    summary="Health check",
    description="Returns `{status: ok}` when the server is running. No authentication required.",
    tags=["system"],
)
async def health() -> dict:
    """Liveness probe."""
    return {"status": "ok", "disclaimer": "Educational software only. Not financial advice."}


# ── Static frontend ────────────────────────────────────────────────────────────
# Mounted LAST so API routes (/analyze, /trace, /stream, /health, /docs) are
# never shadowed.
if _FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
