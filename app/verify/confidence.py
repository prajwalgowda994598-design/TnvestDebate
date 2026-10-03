"""
app/verify/confidence.py
------------------------
Heuristic confidence score (0–100).

This is NOT a calibrated probability.  It is a transparent formula that
surfaces how much evidence was collected, how fresh it is, how cleanly
the fact-check passed, and how decisive the debate was.

Formula
-------
score = weighted_average(
    evidence_coverage   * 0.30,
    data_recency        * 0.20,
    fact_check_pass     * 0.25,
    argument_gap        * 0.15,
    signal_agreement    * 0.10,
) * 100   (clamped to 0–100)

Component definitions
---------------------
evidence_coverage   Fraction of expected data categories that have ≥1 item.
                    Expected: price, fundamental, news, filing.
                    (filing often absent for non-US → counted as 0.5 if absent)

data_recency        Fraction of evidence items dated within RECENCY_DAYS.
                    Items older than STALE_DAYS count as 0.

fact_check_pass     FactCheckResult.pass_rate (already 0–1).
                    Each retry subtracts RETRY_PENALTY from the raw rate.

argument_gap        Measures how decisively the Judge scored one side.
                    gap = abs(bull_avg - bear_avg) / 10.0
                    where bull_avg / bear_avg are the sub-scores mapped to sides.

signal_agreement    1.0 if fundamentals score and sentiment score are on the
                    same side of 5.0, 0.5 if neutral, 0.0 if opposite.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

from app.graph.state import ConfidenceBreakdown, GraphState
from app.verify.fact_check import FactCheckResult

# ── Tuneable constants ─────────────────────────────────────────────────────────
RECENCY_DAYS = 30        # items within this many days are "recent"
STALE_DAYS   = 180       # items older than this are "stale" (count 0)
RETRY_PENALTY = 0.10     # subtracted from fact_check_pass per retry that fired

# Weights when all five components are available.
# When fact_check_pass is N/A (zero citations), it is excluded and the
# remaining four weights are renormalised to sum to 1.0.
WEIGHTS = {
    "evidence_coverage": 0.30,
    "data_recency":      0.20,
    "fact_check_pass":   0.25,
    "argument_gap":      0.15,
    "signal_agreement":  0.10,
}


# ── Component calculators ──────────────────────────────────────────────────────


def _evidence_coverage(state: GraphState) -> float:
    """
    0–1: fraction of expected data categories that have at least one item.
    Filing is treated leniently: if absent but the ticker is non-US, it
    contributes 0.5 rather than 0 (absence is expected, not a gap).
    """
    types_present = {ev.type for ev in state.evidence_pack}

    # US tickers are expected to have all 4; non-US expected to miss filings
    is_non_us = any(
        state.ticker.upper().endswith(s) for s in (".NS", ".BO")
    )

    scores = {
        "price":       1.0 if "price"       in types_present else 0.0,
        "fundamental": 1.0 if "fundamental" in types_present else 0.0,
        "news":        1.0 if "news"        in types_present else 0.0,
        "filing":      (
            0.5 if "filing" not in types_present and is_non_us
            else 1.0 if "filing" in types_present
            else 0.0
        ),
    }
    return sum(scores.values()) / len(scores)


def _data_recency(state: GraphState) -> float:
    """
    0–1: fraction of evidence items that are within RECENCY_DAYS of today.
    Items older than STALE_DAYS count as 0, items in between are linearly
    interpolated.
    """
    today = date.today()
    if not state.evidence_pack:
        return 0.0

    total = 0.0
    for ev in state.evidence_pack:
        age_days = (today - ev.date).days
        if age_days <= RECENCY_DAYS:
            total += 1.0
        elif age_days >= STALE_DAYS:
            total += 0.0
        else:
            # Linear decay between RECENCY_DAYS and STALE_DAYS
            total += 1.0 - (age_days - RECENCY_DAYS) / (STALE_DAYS - RECENCY_DAYS)

    return total / len(state.evidence_pack)


def _fact_check_component(
    fc_result: FactCheckResult,
    retry_count: int,
) -> float | None:
    """
    0–1: fact-check pass rate, penalised for retries.
    None: zero citations were checked — component excluded from score.

    Retries indicate the agents produced bad outputs at least once.
    """
    raw = fc_result.pass_rate
    if raw is None:
        return None  # N/A — caller must exclude this component
    penalised = raw - retry_count * RETRY_PENALTY
    return max(0.0, min(1.0, penalised))


def _argument_gap(state: GraphState) -> float:
    """
    0–1: how decisively the sub-scores deviate from neutral (5.0).

    We measure the mean absolute deviation of all sub-scores from 5.0,
    normalised by 5.0 (the maximum possible deviation).

    A perfectly balanced verdict (all scores = 5.0) → gap = 0.
    A decisive verdict (e.g. fundamentals=9, growth=9, valuation=2) → gap near 1.
    technicals is excluded when 5.0 (the sentinel for "not computed").
    """
    if state.verdict is None:
        return 0.0

    ss = state.verdict.sub_scores
    scores = [ss.fundamentals, ss.growth, ss.valuation, ss.sentiment]
    # Include technicals only if it differs from the neutral sentinel (5.0)
    if ss.technicals != 5.0:
        scores.append(ss.technicals)

    deviations = [abs(s - 5.0) for s in scores]
    mean_dev = sum(deviations) / len(deviations)
    # Normalise: maximum deviation is 5.0 (score of 0 or 10)
    return min(1.0, mean_dev / 5.0)


def _signal_agreement(state: GraphState) -> float:
    """
    0–1: are the sub-score signals pointing the same direction?
    1.0 = fundamentals and sentiment both bullish or both bearish
    0.5 = one or both are neutral (within 0.5 of 5.0)
    0.0 = fundamentals and sentiment are on opposite sides
    """
    if state.verdict is None:
        return 0.5

    ss = state.verdict.sub_scores
    NEUTRAL_BAND = 0.5

    fund_bull   = ss.fundamentals > 5.0 + NEUTRAL_BAND
    fund_bear   = ss.fundamentals < 5.0 - NEUTRAL_BAND
    sent_bull   = ss.sentiment    > 5.0 + NEUTRAL_BAND
    sent_bear   = ss.sentiment    < 5.0 - NEUTRAL_BAND

    if (fund_bull and sent_bull) or (fund_bear and sent_bear):
        return 1.0
    if (fund_bull and sent_bear) or (fund_bear and sent_bull):
        return 0.0
    return 0.5  # one or both are neutral


# ── Public entry point ─────────────────────────────────────────────────────────


def compute_confidence(
    state: GraphState,
    fc_result: FactCheckResult,
) -> ConfidenceBreakdown:
    """
    Compute the heuristic confidence score and return a ConfidenceBreakdown.

    This is called after the fact-check gate, so fc_result already reflects
    any retry outcomes.

    When fact_check_pass is None (zero citations checked), that component is
    excluded and the remaining four weights are renormalised so they still
    sum to 1.0.  The returned fact_check_pass_rate is None (displayed as N/A).
    """
    coverage  = _evidence_coverage(state)
    recency   = _data_recency(state)
    fc_pass   = _fact_check_component(fc_result, state.retry_count)
    gap       = _argument_gap(state)
    agreement = _signal_agreement(state)

    # Build active components (exclude fact_check when N/A)
    active: dict[str, float] = {
        "evidence_coverage": coverage,
        "data_recency":      recency,
        "argument_gap":      gap,
        "signal_agreement":  agreement,
    }
    active_weights = {k: WEIGHTS[k] for k in active}

    if fc_pass is not None:
        active["fact_check_pass"] = fc_pass
        active_weights["fact_check_pass"] = WEIGHTS["fact_check_pass"]

    # Renormalise weights so they sum to 1.0 regardless of exclusions
    total_weight = sum(active_weights.values())
    weighted = sum(
        active[k] * (active_weights[k] / total_weight)
        for k in active
    )
    score = int(round(max(0.0, min(1.0, weighted)) * 100))

    # One-line explanation using only present components
    _label = {
        "evidence_coverage": "evidence coverage",
        "data_recency":      "data recency",
        "fact_check_pass":   "fact-check rate",
        "argument_gap":      "argument gap",
        "signal_agreement":  "signal agreement",
    }
    weighted_vals = {
        _label[k]: active[k] * (active_weights[k] / total_weight)
        for k in active
    }
    best  = max(weighted_vals, key=weighted_vals.__getitem__)
    worst = min(weighted_vals, key=weighted_vals.__getitem__)

    if score >= 60:
        explanation = f"Pulled up by strong {best}; limited by weak {worst}."
    elif score >= 40:
        explanation = f"Moderate confidence: {best} is solid but {worst} is weak."
    else:
        explanation = f"Low confidence: {worst} is the main drag; treat verdict with caution."

    return ConfidenceBreakdown(
        score=score,
        evidence_coverage=round(coverage, 3),
        data_recency_score=round(recency, 3),
        fact_check_pass_rate=round(fc_pass, 3) if fc_pass is not None else None,
        argument_gap=round(gap, 3),
        signal_agreement=round(agreement, 3),
        explanation=explanation,
    )
