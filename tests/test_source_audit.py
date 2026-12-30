"""Tests for app/verify/source_audit.py (pure functions, no network)."""

from __future__ import annotations

import json
from datetime import date, timedelta

from app.graph.state import Evidence
from app.verify.source_audit import audit_evidence

TODAY = date(2026, 6, 1)


def _ev(i: int, type_: str, source: str, days_old: int, desc: str = "x") -> Evidence:
    return Evidence(id=f"E{i}", type=type_, source=source,
                    date=TODAY - timedelta(days=days_old),
                    value_or_text="v", description=desc)


def test_news_age_buckets():
    pack = [_ev(1, "news", "Moneycontrol", 10), _ev(2, "news", "Moneycontrol", 100),
            _ev(3, "news", "Moneycontrol", 200)]
    r = audit_evidence(pack, TODAY)
    assert r["summary"] == {"recent": 1, "aging": 1, "stale": 1, "as_of_unknown": 0}
    assert [i["id"] for i in r["stale_items"]] == ["E3"]
    assert r["stale_items"][0]["age_days"] == 200


def test_fundamentals_are_never_flagged_fresh_or_stale():
    r = audit_evidence([_ev(1, "fundamental", "yfinance", 0)], TODAY)
    assert r["summary"]["as_of_unknown"] == 1
    assert r["summary"]["recent"] == 0 and r["summary"]["stale"] == 0
    assert any("cannot be checked" in n for n in r["notes"])


def test_price_older_than_five_days_is_stale():
    r = audit_evidence([_ev(1, "price", "yfinance", 3), _ev(2, "technical", "indicators.py", 9)], TODAY)
    assert r["summary"]["recent"] == 1 and r["summary"]["stale"] == 1
    assert any("price or indicator" in n for n in r["notes"])


def test_publisher_tiers():
    pack = [_ev(1, "news", "The Economic Times", 1), _ev(2, "news", "Random Stock Blog", 1),
            _ev(3, "fundamental", "yfinance", 0)]
    tiers = {s["name"]: s["tier"] for s in audit_evidence(pack, TODAY)["sources"]}
    assert tiers == {"The Economic Times": "recognised", "Random Stock Blog": "unrated",
                     "yfinance": "data_feed"}


def test_unknown_publisher_is_unrated_not_unreliable():
    r = audit_evidence([_ev(1, "news", "Mintos Weekly", 1)], TODAY)
    assert r["sources"][0]["tier"] == "unrated"
    assert any("recognised-outlet" in n for n in r["notes"])


def test_single_publisher_note():
    r = audit_evidence([_ev(1, "news", "Moneycontrol", 1), _ev(2, "news", "Moneycontrol", 2)], TODAY)
    assert any("one publisher" in n for n in r["notes"])
    assert r["sources"][0]["items"] == 2


def test_empty_pack():
    r = audit_evidence([], TODAY)
    assert r["total_items"] == 0 and r["sources"] == []
    assert any("No evidence" in n for n in r["notes"])


def test_future_date_clamps_age_to_zero():
    r = audit_evidence([_ev(1, "news", "Moneycontrol", -2)], TODAY)
    assert r["summary"]["recent"] == 1


def test_result_is_json_serialisable():
    json.dumps(audit_evidence([_ev(1, "news", "Moneycontrol", 5)], TODAY))
