"""Tests for app/tools/risk_analyzer.py (pure functions, no network)."""

from __future__ import annotations

import json
import math
import random

import pytest

from app.tools.risk_analyzer import (
    MIN_RETURNS,
    classify_risk,
    compute_risk_metrics,
)


def _walk(n: int = 260, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    p, out = 100.0, []
    for _ in range(n):
        p *= 1 + rng.gauss(0.0004, 0.015)
        out.append(p)
    return out


def test_returns_expected_shape_and_ranges():
    r = compute_risk_metrics(_walk())
    assert r["max_drawdown_pct"] <= 0
    assert r["var_95_pct"] >= 0
    assert r["volatility_pct"] > 0
    assert 0 <= r["risk_score"] <= 100
    assert r["risk_level"] in {"low", "moderate", "high", "very_high"}
    assert r["observations"] == 259


def test_result_is_json_serialisable_and_finite():
    r = compute_risk_metrics(_walk())
    json.dumps(r, allow_nan=False)  # raises on inf/nan
    assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))


def test_too_little_history_raises():
    with pytest.raises(ValueError):
        compute_risk_metrics([100.0] * MIN_RETURNS)


def test_missing_fundamentals_gives_none_not_a_fake_score():
    r = compute_risk_metrics(_walk(), {})
    assert r["financial_health_score"] is None
    assert r["debt_to_equity"] is None
    assert "Debt/Equity" in r["missing"] and "Current Ratio" in r["missing"]


def test_debt_to_equity_is_rescaled_from_percent():
    r = compute_risk_metrics(_walk(), {"Debt/Equity": 45.0, "Current Ratio": 2.0})
    assert r["debt_to_equity"] == pytest.approx(0.45)
    assert r["financial_health_score"] == 100.0


def test_negative_equity_is_penalised():
    r = compute_risk_metrics(_walk(), {"Debt/Equity": -50.0, "Current Ratio": 0.8})
    assert r["financial_health_score"] == 30.0


def test_sortino_is_none_when_no_downside():
    rising = [100.0 * 1.001 ** i for i in range(100)]
    assert compute_risk_metrics(rising)["sortino_ratio"] is None


def test_non_numeric_fundamentals_are_ignored():
    r = compute_risk_metrics(_walk(), {"Debt/Equity": "N/A", "Current Ratio": None})
    assert r["financial_health_score"] is None


@pytest.mark.parametrize("score,level", [(0, "low"), (24.9, "low"), (25, "moderate"),
                                         (50, "high"), (74.9, "high"), (75, "very_high")])
def test_classify_boundaries(score, level):
    assert classify_risk(score) == level
