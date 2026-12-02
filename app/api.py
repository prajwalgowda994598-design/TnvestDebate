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
from app.tools.market_data import normalize_ticker, validate_ticker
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
    ticker: str

class AnalyzeResponse(BaseModel):
    run_id: str
    ticker: str
    user: Optional[str] = None   # email of the requesting user, if authenticated
    message: str


# ── SSE helpers ────────────────────────────────────────────────────────────────

def _sse(event: str, data: dict | list | str) -> str:
    """Format a single SSE message."""
    payload = json.dumps(data) if not isinstance(data, str) else data
    return f"event: {event}\ndata: {payload}\n\n"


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
            # Honesty: do NOT emit verdict or confidence when the run failed.
            # Emit a dedicated event so the UI can show a clear error state.
            _enqueue(loop, run_id, "run_failed", {
                "reasons": final.run_failure_reasons,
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


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    req: AnalyzeRequest,
    user: Optional[dict] = Depends(_analyze_user),
) -> AnalyzeResponse:
    """
    Start a debate run for the given ticker.
    Returns immediately with the run_id; stream events via GET /stream/{run_id}.
    Requires auth by default; set REQUIRE_AUTH=false in .env to allow anonymous runs.
    """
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


@app.get("/traces")
async def list_traces(user: dict = Depends(current_user)) -> list[dict]:
    """
    Return a summary list of the current user's past runs, newest first.
    Each item: {id, ticker, verdict, created_at}.
    Always requires authentication — there is no anonymous trace history.
    """
    return get_traces(user["id"])


@app.get("/trace/{run_id}")
async def get_trace(
    run_id: str,
    user: dict = Depends(current_user),
) -> dict:
    """
    Return the full stored state for a completed run.

    Security: returns 404 (not 403) for runs that belong to other users so that
    run_id enumeration does not reveal whether a run exists.
    Returns 202 if the run is still in progress (in-memory, not yet persisted).
    """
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


@app.get("/stream/{run_id}")
async def stream(run_id: str) -> StreamingResponse:
    """
    SSE stream for a debate run.
    No auth required — the run_id is already a secret (UUID).
    """
    with _run_lock:
        if run_id not in _runs:
            raise HTTPException(status_code=404, detail="run_id not found")

    q = _sse_queues.get(run_id)
    if q is None:
        raise HTTPException(status_code=404, detail="No SSE queue for this run")

    async def event_generator() -> AsyncGenerator[str, None]:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=120.0)
                yield msg
                if '"done"' in msg:
                    break
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/market/today")
async def market_today() -> dict:
    """
    Return today's market data for the 20-ticker watchlist.
    Tries a live yfinance fetch; falls back to the last saved snapshot
    with {"stale": true} if the live fetch fails.
    No auth required — market data is public.
    """
    return get_market_today()


@app.get("/market/listings")
async def market_listings() -> dict:
    """
    Return new listings from data/listings.json.
    Hand-maintained file — see data/listings.json for instructions.
    No auth required.
    """
    return get_listings()


@app.get("/investors")
async def investors() -> dict:
    """
    Return top investor holdings from data/investors.json.
    Hand-maintained file — see data/investors.json for instructions.
    No auth required.
    """
    return get_investors()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "disclaimer": "Educational software only. Not financial advice."}


# ── Static frontend ────────────────────────────────────────────────────────────
# Mounted LAST so API routes (/analyze, /trace, /stream, /health, /docs) are
# never shadowed.
if _FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
