"""
app/verify/source_audit.py
--------------------------
Audit of the Evidence Pack: who each item came from and how old it is.

Pure functions over the stored Evidence items. No network, no LLM.

What this can and cannot say
- News items carry the publish date, price/technical items carry the last bar
  date, so their age is meaningful.
- Fundamentals are stamped with the FETCH date by the Researcher, not the
  reporting period, so their age cannot be checked. They are reported as
  "as_of_unknown" and never as fresh or stale.
- Publisher recognition is a small hand-maintained list. It says the outlet is
  a known publication, not that a given article is accurate. Anything not on the
  list is "unrated", not "unreliable".
- Evidence items store no article URL, so none is shown.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from typing import Optional

from app.graph.state import Evidence
from app.verify.confidence import RECENCY_DAYS, STALE_DAYS

MARKET_FRESH_DAYS = 5  # covers weekends and exchange holidays

DATA_FEEDS = {"yfinance", "indicators.py"}

# Hand-maintained. Lower-case, leading "the " removed (see _norm).
RECOGNISED_PUBLISHERS = {
    "reuters", "reuters india", "bloomberg", "bloombergquint", "bloomberg quint",
    "moneycontrol", "economic times", "economictimes", "et markets", "et now",
    "business standard", "livemint", "mint", "hindu businessline", "business line",
    "hindu", "financial express", "cnbc-tv18", "cnbctv18", "cnbc", "ndtv profit",
    "business today", "hindustan times", "times of india", "zee business",
    "financial times", "wall street journal", "wsj", "forbes india",
}


def _norm(name: str) -> str:
    n = name.strip().lower()
    return n[4:] if n.startswith("the ") else n


def _status(ev_type: str, age_days: int) -> str:
    if ev_type == "fundamental":
        return "as_of_unknown"
    if ev_type in ("price", "technical"):
        return "recent" if age_days <= MARKET_FRESH_DAYS else "stale"
    if age_days <= RECENCY_DAYS:
        return "recent"
    if age_days >= STALE_DAYS:
        return "stale"
    return "aging"


def _tier(name: str, types: set[str]) -> str:
    if "news" not in types:
        return "data_feed"
    return "recognised" if _norm(name) in RECOGNISED_PUBLISHERS else "unrated"


def audit_evidence(evidence: list[Evidence], today: Optional[date] = None) -> dict:
    today = today or date.today()
    summary = Counter({"recent": 0, "aging": 0, "stale": 0, "as_of_unknown": 0})
    groups: dict[str, dict] = defaultdict(
        lambda: {"types": set(), "dates": [], "status": Counter()}
    )
    stale_items: list[dict] = []

    for ev in evidence:
        age = max(0, (today - ev.date).days)
        status = _status(ev.type, age)
        summary[status] += 1
        g = groups[ev.source]
        g["types"].add(ev.type)
        g["dates"].append(ev.date)
        g["status"][status] += 1
        if status == "stale":
            stale_items.append({
                "id": ev.id, "type": ev.type, "source": ev.source,
                "description": ev.description, "date": ev.date.isoformat(), "age_days": age,
            })

    sources = []
    for name, g in groups.items():
        sources.append({
            "name": name,
            "tier": _tier(name, g["types"]),
            "types": sorted(g["types"]),
            "items": len(g["dates"]),
            "newest": max(g["dates"]).isoformat(),
            "oldest": min(g["dates"]).isoformat(),
            "status": dict(g["status"]),
        })
    sources.sort(key=lambda s: (-s["items"], s["name"]))

    news = [s for s in sources if "news" in s["types"]]
    news_items = sum(s["items"] for s in news)
    notes: list[str] = []
    if not evidence:
        notes.append("No evidence was collected for this run.")
    if not news_items:
        notes.append("No news evidence was collected, so the debate has no headline context.")
    else:
        stale_news = sum(s["status"].get("stale", 0) for s in news)
        aging_news = sum(s["status"].get("aging", 0) for s in news)
        if stale_news or aging_news:
            notes.append(
                f"{stale_news + aging_news} of {news_items} news items are older than "
                f"{RECENCY_DAYS} days ({stale_news} older than {STALE_DAYS})."
            )
        if len(news) == 1:
            notes.append("All headlines come from one publisher.")
        if all(s["tier"] == "unrated" for s in news):
            notes.append("No headline comes from a publisher on the recognised-outlet list.")
    if summary["as_of_unknown"]:
        notes.append(
            "Fundamental values carry the date they were fetched, not a reporting date, "
            "so their age cannot be checked."
        )
    stale_market = [i for i in stale_items if i["type"] in ("price", "technical")]
    if stale_market:
        notes.append(f"{len(stale_market)} price or indicator items are more than "
                     f"{MARKET_FRESH_DAYS} days old.")

    return {
        "as_of": today.isoformat(),
        "total_items": len(evidence),
        "summary": dict(summary),
        "sources": sources,
        "stale_items": stale_items,
        "notes": notes,
        "limits": "Recognised-outlet status is a hand-maintained list and does not vouch for any single "
                  "article. Evidence items store no article links.",
    }
