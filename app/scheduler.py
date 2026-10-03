"""
app/scheduler.py
----------------
Daily market snapshot scheduler using APScheduler 3.x.

Schedule: Monday–Friday at 16:00 Asia/Kolkata (IST) — just after NSE closes.
The job calls build_today() and writes the result to data/market_snapshot.json
so that /market/today can fall back to it if the live fetch fails.

APScheduler 3.x on Python 3.14
-------------------------------
apscheduler==3.x uses pkg_resources internally, which triggers a
DeprecationWarning on Python 3.12+ (and 3.14).  We suppress that warning at
scheduler start.  Functionality is unaffected.

If you hit an ImportError on "pkg_resources", install setuptools:
    pip install setuptools

apscheduler 4.x (async-first) is a complete rewrite and not yet stable.
We pin to 3.x in requirements.txt.

Usage
-----
Call start() from FastAPI's startup handler and stop() from the shutdown handler.
The scheduler runs in a background thread — it does not block the event loop.
"""

from __future__ import annotations

import logging
import warnings

log = logging.getLogger(__name__)

# Suppress the pkg_resources DeprecationWarning emitted by apscheduler 3.x on
# Python 3.12+.  The scheduler works correctly despite the warning.
warnings.filterwarnings(
    "ignore",
    message=".*pkg_resources.*",
    category=DeprecationWarning,
)

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from app.tools.market import build_today, save_snapshot

_scheduler: BackgroundScheduler | None = None


def _daily_snapshot_job() -> None:
    """
    Fetch today's market data and write it to the snapshot file.
    Any exception is caught and logged — the scheduler must not crash.
    """
    log.info("Scheduler: running daily market snapshot job")
    try:
        data = build_today()
        save_snapshot(data)
        log.info(
            "Scheduler: snapshot saved — %d stocks, %d errors",
            len(data["stocks"]), len(data["errors"]),
        )
    except Exception as exc:
        log.error("Scheduler: daily snapshot job failed — %s", exc, exc_info=True)


def start() -> None:
    """
    Start the background scheduler.
    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        return

    _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")

    # Run Mon–Fri at 16:00 IST, just after NSE market close.
    _scheduler.add_job(
        _daily_snapshot_job,
        trigger=CronTrigger(
            day_of_week="mon-fri",
            hour=16,
            minute=0,
            timezone="Asia/Kolkata",
        ),
        id="daily_market_snapshot",
        replace_existing=True,
        misfire_grace_time=3600,  # allow up to 1 h late if server was down
    )

    _scheduler.start()
    log.info("Scheduler started — daily snapshot at 16:00 IST Mon–Fri")


def stop() -> None:
    """
    Gracefully stop the background scheduler.
    Safe to call even if the scheduler was never started.
    """
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
        log.info("Scheduler stopped")
    _scheduler = None
