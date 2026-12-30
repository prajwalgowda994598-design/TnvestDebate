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
    argument_gap        * 0.15,   ← weight halved to 0.075 when coverage < 0.5
    signal_agreement    * 0.10,   ← excluded (N/A) when <2 real-data signals
) * 100   (clamped to 0–100)

Hard cap: coverage < 0.50 → score capped at 40.

Component definitions
---------------------
evidence_coverage   Fraction of expected data categories that have ≥1 item.
                    Expected: price, fundamental, news, filing.
                    (filing often absent for non-US → counted as 0.5 if absent)

data_recency        Fraction of evidence items dated within RECENCY_DAYS.
                    Items older than STALE_DAYS count as 0.

fact_check_pass     FactCheckResult.pass_rate (already 0–1).
                    Each retry subtracts RETRY_PENALTY from the raw rate.
                    Excluded (N/A) when zero citations checked.

argument_gap        Measures how decisively the Judge scored one side.
                    gap = mean absolute deviation of sub-scores from 5.0.
                    Weight is halved when evidence coverage < 0.5 (thin evidence
                    means a big gap may just reflect the LLM's bias, not real signal).

signal_agreement    1.0 if fundamentals and sentiment are on the same side of 5.0,
                    0.5 if neutral, 0.0 if opposite.
                    Excluded (N/A) when fewer than 2 of {fundamentals, news,
                    technicals} have real data (i.e. non-5.0 sub-scores that were
                    actually backed by evidence).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

from app.graph.state import ConfidenceBreakdown, GraphState
from app.verify.fact_check import FactCheckResult

# ── Tuneable constants ─────────────────────────────────────────────────────────
RECENCY_DAYS   = 30        # items within this many days are "recent"
STALE_DAYS     = 180       # items older than this are "stale" (count 0)
RETRY_PENALTY  = 0.10      # subtracted from fact_check_pass per retry that fired

# Hard cap thresholds
LOW_COVERAGE_THRESHOLD = 0.50  # below this, cap the final score
LOW_COVERAGE_CAP       = 40    # maximum score when coverage is below threshold

# Partial debate penalty per failed agent (points subtracted from final 0-100 score)
PARTIAL_DEBATE_PENALTY = 10

# Weights when all five components are available.
# Individual components may be excluded; remaining weights are renormalised.
WEIGHTS = {
    "evidence_coverage": 0.30,
    "data_recency":      0.20,
    "fact_check_pass":   0.25,
    "argument_gap":      0.15,
    "signal_agreement":  0.10,
}

# When evidence is thin (coverage < LOW_COVERAGE_THRESHOLD), argument_gap gets
# a reduced weight because a decisive sub-score spread may just be LLM bias.
THIN_EVIDENCE_GAP_WEIGHT = 0.075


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
    None sub-scores and technicals==5.0 (no-data sentinel) are excluded.
    """
    if state.verdict is None:
        return 0.0

    ss = state.verdict.sub_scores
    # Only include sub-scores that were actually set (non-None) and not the 5.0
    # neutral/no-data sentinel for technicals.
    raw = [ss.fundamentals, ss.growth, ss.valuation, ss.sentiment]
    scores = [s for s in raw if s is not None]
    if ss.technicals is not None and ss.technicals != 5.0:
        scores.append(ss.technicals)

    if not scores:
        return 0.0

    deviations = [abs(s - 5.0) for s in scores]
    mean_dev = sum(deviations) / len(deviations)
    # Normalise: maximum deviation is 5.0 (score of 0 or 10)
    return min(1.0, mean_dev / 5.0)


def _count_real_data_signals(state: GraphState) -> int:
    """
    Count how many of {fundamentals, news, technicals} have real backing data.

    A signal is considered "real" when the corresponding evidence type is
    present in the evidence pack AND the corresponding sub-score deviates from
    the neutral 5.0 sentinel.  This prevents treating the LLM's default 5.0
    placeholders as informative signals.

    Returns an int in 0..3.
    """
    if state.verdict is None:
        return 0

    types_present = {ev.type for ev in state.evidence_pack}
    ss = state.verdict.sub_scores
    count = 0

    # fundamentals: evidence type "fundamental" present AND score is a real value
    if "fundamental" in types_present and ss.fundamentals is not None and ss.fundamentals != 5.0:
        count += 1

    # news/sentiment: evidence type "news" present AND sentiment score is real
    if "news" in types_present and ss.sentiment is not None and ss.sentiment != 5.0:
        count += 1

    # technicals: sub-score explicitly set away from neutral/None sentinel
    if ss.technicals is not None and ss.technicals != 5.0:
        count += 1

    return count


def _signal_agreement(state: GraphState) -> float | None:
    """
    0–1: are the sub-score signals pointing the same direction?

    Returns None (excluded from score) when fewer than 2 real-data signals
    exist — there is not enough information to measure agreement, and
    treating two 5.0 default placeholders as "neutral agreement" would
    silently inflate the score.

    1.0 = fundamentals and sentiment both bullish or both bearish
    0.5 = one or both are neutral (within 0.5 of 5.0)
    0.0 = fundamentals and sentiment are on opposite sides
    """
    real_count = _count_real_data_signals(state)
    if real_count < 2:
        return None  # not enough real signals — exclude from score

    if state.verdict is None:
        return None

    ss = state.verdict.sub_scores
    NEUTRAL_BAND = 0.5

    fund  = ss.fundamentals if ss.fundamentals is not None else 5.0
    sent  = ss.sentiment    if ss.sentiment    is not None else 5.0

    fund_bull   = fund > 5.0 + NEUTRAL_BAND
    fund_bear   = fund < 5.0 - NEUTRAL_BAND
    sent_bull   = sent > 5.0 + NEUTRAL_BAND
    sent_bear   = sent < 5.0 - NEUTRAL_BAND

    directions: list[str] = []
    if fund_bull:
        directions.append("bullish")
    elif fund_bear:
        directions.append("bearish")

    if sent_bull:
        directions.append("bullish")
    elif sent_bear:
        directions.append("bearish")

    # Nifty 3M relative performance (alpha): bullish if > +2%, bearish if < -2%, else neutral
    for ev in state.evidence_pack:
        desc = (ev.description or "").lower()
        if "nifty" in desc and "alpha" in desc and isinstance(ev.value_or_text, (int, float)):
            alpha = float(ev.value_or_text)
            if alpha > 2.0:
                directions.append("bullish")
            elif alpha < -2.0:
                directions.append("bearish")
            break

    if not directions:
        return 0.5
    unique = set(directions)
    if len(unique) == 1 and len(directions) >= 2:
        return 1.0
    if len(unique) > 1:
        return 0.0
    return 0.5  # only one directional signal, others neutral


# ── Public entry point ─────────────────────────────────────────────────────────


def compute_confidence(
    state: GraphState,
    fc_result: FactCheckResult,
    failed_agents: Optional[list[str]] = None,
) -> ConfidenceBreakdown:
    """
    Compute the heuristic confidence score and return a ConfidenceBreakdown.

    Exclusion rules (components removed and weights renormalised):
    - fact_check_pass: excluded when zero citations were checked.
    - signal_agreement: excluded when <2 real-data signals exist.

    Weight adjustment:
    - argument_gap weight is halved when coverage < LOW_COVERAGE_THRESHOLD.

    Hard cap:
    - score is capped at LOW_COVERAGE_CAP when coverage < LOW_COVERAGE_THRESHOLD.

    Partial debate penalty:
    - Each failed agent reduces the final score by PARTIAL_DEBATE_PENALTY points.
    """
    if failed_agents is None:
        failed_agents = []
    coverage  = _evidence_coverage(state)
    recency   = _data_recency(state)
    fc_pass   = _fact_check_component(fc_result, state.retry_count)
    gap       = _argument_gap(state)
    agreement = _signal_agreement(state)  # may be None

    # Determine argument_gap weight — halved when evidence is thin
    gap_weight = (
        THIN_EVIDENCE_GAP_WEIGHT
        if coverage < LOW_COVERAGE_THRESHOLD
        else WEIGHTS["argument_gap"]
    )

    # Build active components (exclude N/A components)
    active: dict[str, float] = {
        "evidence_coverage": coverage,
        "data_recency":      recency,
        "argument_gap":      gap,
    }
    active_weights: dict[str, float] = {
        "evidence_coverage": WEIGHTS["evidence_coverage"],
        "data_recency":      WEIGHTS["data_recency"],
        "argument_gap":      gap_weight,
    }

    if fc_pass is not None:
        active["fact_check_pass"] = fc_pass
        active_weights["fact_check_pass"] = WEIGHTS["fact_check_pass"]

    if agreement is not None:
        active["signal_agreement"] = agreement
        active_weights["signal_agreement"] = WEIGHTS["signal_agreement"]

    # Renormalise weights so they sum to 1.0 regardless of exclusions
    total_weight = sum(active_weights.values())
    weighted = sum(
        active[k] * (active_weights[k] / total_weight)
        for k in active
    )
    raw_score = int(round(max(0.0, min(1.0, weighted)) * 100))

    # Hard cap: low coverage → cap at LOW_COVERAGE_CAP
    capped = coverage < LOW_COVERAGE_THRESHOLD
    score  = min(raw_score, LOW_COVERAGE_CAP) if capped else raw_score

    # Partial debate penalty: each failed agent reduces score
    if failed_agents:
        penalty = len(failed_agents) * PARTIAL_DEBATE_PENALTY
        score = max(0, score - penalty)

    # One-line explanation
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

    cap_note = (
        f" Score capped at {LOW_COVERAGE_CAP} — coverage below 50%."
        if capped and raw_score > LOW_COVERAGE_CAP
        else ""
    )

    partial_note = (
        f" Penalised {len(failed_agents)} failed agent(s): {', '.join(failed_agents)}."
        if failed_agents
        else ""
    )

    if score >= 60:
        explanation = f"Pulled up by strong {best}; limited by weak {worst}.{cap_note}{partial_note}"
    elif score >= 40:
        explanation = f"Moderate confidence: {best} is solid but {worst} is weak.{cap_note}{partial_note}"
    else:
        explanation = (
            f"Low confidence: {worst} is the main drag; treat verdict with caution."
            + cap_note + partial_note
        )

    return ConfidenceBreakdown(
        score=score,
        evidence_coverage=round(coverage, 3),
        data_recency_score=round(recency, 3),
        fact_check_pass_rate=round(fc_pass, 3) if fc_pass is not None else None,
        argument_gap=round(gap, 3),
        signal_agreement=round(agreement, 3) if agreement is not None else None,
        explanation=explanation,
    )
