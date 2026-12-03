"""
app/tasks.py
------------
In-memory task store for debate runs.

Each task has a status ("running" | "done" | "failed"), the completed
GraphState (once the debate finishes), and an optional error message.

Design notes
------------
- run_debate_async() is the entry-point called by api.py's POST /analyze.
  It wraps debate_graph.invoke() in a background thread and updates the store.
- Tasks expire after TASK_CLEANUP_MINUTES (env, default 60) minutes.
  A lightweight time-based cleanup runs on every store access — no scheduler needed.
- Thread-safe: all mutations go through a single threading.Lock.
- The store is purposely separate from api.py so tests can import it in isolation.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from app.graph.state import GraphState

log = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────

TASK_CLEANUP_MINUTES: int = int(os.getenv("TASK_CLEANUP_MINUTES", "60"))
_CLEANUP_AFTER_SEC: float = TASK_CLEANUP_MINUTES * 60.0


# ── Task record ────────────────────────────────────────────────────────────────

class TaskRecord:
    """Mutable record for one debate run."""

    __slots__ = ("status", "state", "error", "created_at", "updated_at")

    def __init__(self) -> None:
        self.status: str = "running"               # "running" | "done" | "failed"
        self.state: Optional[GraphState] = None    # set when done
        self.error: Optional[str] = None           # set when failed
        self.created_at: float = time.monotonic()
        self.updated_at: float = time.monotonic()

    def mark_done(self, state: GraphState) -> None:
        self.state = state
        self.status = "done"
        self.updated_at = time.monotonic()

    def mark_failed(self, error: str) -> None:
        self.error = error
        self.status = "failed"
        self.updated_at = time.monotonic()

    @property
    def age_sec(self) -> float:
        return time.monotonic() - self.created_at


# ── In-memory store ────────────────────────────────────────────────────────────

_store: dict[str, TaskRecord] = {}
_store_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=4)


def _evict_expired() -> None:
    """Remove tasks older than TASK_CLEANUP_MINUTES. Must be called under _store_lock."""
    expired = [tid for tid, rec in _store.items() if rec.age_sec > _CLEANUP_AFTER_SEC]
    for tid in expired:
        del _store[tid]
        log.debug("tasks: evicted expired task %s", tid)


def get_task(task_id: str) -> Optional[TaskRecord]:
    """Return the TaskRecord for task_id, or None if not found / expired."""
    with _store_lock:
        _evict_expired()
        return _store.get(task_id)


def _register(task_id: str) -> TaskRecord:
    """Create a new 'running' record for task_id."""
    rec = TaskRecord()
    with _store_lock:
        _evict_expired()
        _store[task_id] = rec
    return rec


# ── Background debate runner ───────────────────────────────────────────────────

def _worker(task_id: str, ticker: str) -> None:
    """
    Runs debate_graph.invoke() synchronously in a worker thread.
    Updates the TaskRecord when done or on error.
    """
    from app.graph.workflow import debate_graph  # local import avoids circular

    rec = get_task(task_id)
    if rec is None:
        log.warning("tasks: worker started but task %s not found in store", task_id)
        return

    try:
        initial = GraphState(ticker=ticker, run_id=task_id)
        result = debate_graph.invoke(initial)
        final = GraphState(**result) if isinstance(result, dict) else result
        rec.mark_done(final)
        log.info("tasks: run %s finished — ticker=%s", task_id, ticker)
    except Exception as exc:
        log.exception("tasks: run %s failed — %s", task_id, exc)
        rec.mark_failed(str(exc))


def run_debate_async(task_id: str, ticker: str) -> None:
    """
    Submit a debate run to the thread-pool executor.
    The task is registered as "running" before the future is dispatched so that
    GET /verdict and GET /evidence can observe it immediately.
    """
    _register(task_id)
    _executor.submit(_worker, task_id, ticker)
    log.info("tasks: submitted run %s for ticker=%s", task_id, ticker)
