"""
app/agents/chart_reader.py
--------------------------
Chart Reader agent.

What it does
------------
1. Pulls closing prices from the evidence pack (type="price", description
   contains "closing" or is the latest-close entry).
2. Falls back to fetching fresh price history via market_data.py if needed.
3. Computes all indicators in pure Python (app/tools/indicators.py).
4. Adds each computed value as a new Evidence item (type="technical").
5. Calls the LLM to *interpret* the numbers in plain English — the LLM
   is given the computed values and asked to summarise the technical picture.
   It does NOT recompute anything.
6. Returns the interpretation as state.technicals (a short string) and the
   new technical Evidence items appended to state.evidence_pack.

Design notes
------------
- If price data is insufficient (< 30 bars), the agent records a fetch_error
  and sets technicals to a short "insufficient data" note.
- The LLM interpretation step is optional: if it fails, the agent still
  populates the evidence pack with computed values and writes a fallback
  plain-text summary from the raw numbers.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from app.graph.state import AgentCall, Evidence, GraphState
from app.llm import FAST_MODEL, call_structured, fast_client
from app.tools.indicators import compute_all
from app.tools.market_data import fetch_price_history
from pydantic import BaseModel

log = logging.getLogger(__name__)

MIN_BARS = 30  # minimum price bars needed for meaningful indicators


# ── LLM output schema ─────────────────────────────────────────────────────────

class TechnicalSummary(BaseModel):
    """Structured output from the LLM interpretation step."""
    summary: str        # 3-5 sentence plain-English interpretation
    bias: str           # "bullish" | "bearish" | "neutral"
    key_signals: list[str]  # 2-4 bullet points, each citing a computed value


SYSTEM_PROMPT = """\
You are a technical analyst. You are given a set of computed indicator values
for a stock. Your job is to interpret what these numbers mean in plain English.

Rules:
- Do NOT recompute or invent numbers. Only interpret the values given to you.
- Summarise the overall technical picture in 3-5 sentences.
- State your bias: "bullish", "bearish", or "neutral".
- List 2-4 key signals (one per bullet), each referencing a specific value.
- Do not give investment advice. Just describe what the indicators show.
"""


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_prices_from_state(state: GraphState) -> list[float]:
    """
    Extract an ordered list of closing prices from the evidence pack.
    Uses evidence items of type 'price' that contain daily close data.
    """
    # We store individual close prices as evidence, but only the most recent
    # single close, not the full series.  So we must re-fetch from yfinance.
    # (The full series is used only within the Researcher for derived metrics.)
    return []


def _fallback_summary(indicators: dict) -> str:
    """Build a plain-text summary from raw numbers without using the LLM."""
    parts = []
    regime = indicators.get("trend_regime", "unknown")
    parts.append(f"Trend regime: {regime}.")

    rsi_val = indicators.get("rsi_14")
    if rsi_val is not None:
        if rsi_val > 70:
            parts.append(f"RSI {rsi_val:.1f} — overbought territory.")
        elif rsi_val < 30:
            parts.append(f"RSI {rsi_val:.1f} — oversold territory.")
        else:
            parts.append(f"RSI {rsi_val:.1f} — neutral range.")

    vol = indicators.get("volatility_pct")
    if vol is not None:
        parts.append(f"Annualised volatility: {vol:.1f}%.")

    dd = indicators.get("max_drawdown_pct")
    if dd is not None:
        parts.append(f"Max drawdown over period: {dd:.1f}%.")

    macd_hist = indicators.get("macd_histogram")
    if macd_hist is not None:
        direction = "positive" if macd_hist > 0 else "negative"
        parts.append(f"MACD histogram: {macd_hist:.4f} ({direction}).")

    return " ".join(parts) if parts else "Insufficient data for technical summary."


def run_chart_reader(state: GraphState) -> dict:
    """LangGraph node function."""
    timestamp = _iso_now()
    errors = list(state.fetch_errors)

    ticker = state.ticker

    # ── 1. Fetch price history ────────────────────────────────────────────────
    price_rows, fetch_err = fetch_price_history(ticker)
    if fetch_err:
        errors.append(f"ChartReader price fetch: {fetch_err}")

    closes = [r["close"] for r in price_rows]
    last_date = price_rows[-1]["date"] if price_rows else None
    
    # Track reachable sources (price data was fetched)
    reachable = ["price"] if price_rows else []

    if len(closes) < MIN_BARS:
        msg = (
            f"ChartReader: only {len(closes)} price bars available "
            f"(need {MIN_BARS}); skipping technical indicators."
        )
        errors.append(msg)
        trace_entry = AgentCall(
            agent="ChartReader",
            timestamp=timestamp,
            input_summary=f"ticker={ticker}",
            output_summary=msg,
        )
        return {
            "technicals": "Insufficient price data for technical analysis.",
            "fetch_errors": errors,
            "trace": state.trace + [trace_entry],
            "reachable_sources": {**state.reachable_sources, "ChartReader": reachable},
        }

    # ── 2. Compute all indicators in Python ───────────────────────────────────
    indicators = compute_all(closes)

    # ── 3. Add each computed value as a technical Evidence item ───────────────
    new_evidence = list(state.evidence_pack)
    initial_ev_count = len(state.evidence_pack)
    ev_counter = max((int(e.id[1:]) for e in state.evidence_pack), default=0)

    # Map indicator key → (description, unit)
    indicator_meta: dict[str, tuple[str, Optional[str]]] = {
        "sma_50":           ("SMA 50",                      "price"),
        "sma_200":          ("SMA 200",                     "price"),
        "rsi_14":           ("RSI 14",                      "0-100"),
        "macd_line":        ("MACD line (12,26,9)",         None),
        "macd_signal":      ("MACD signal (9)",             None),
        "macd_histogram":   ("MACD histogram",              None),
        "bb_upper":         ("Bollinger upper (20,2σ)",     "price"),
        "bb_middle":        ("Bollinger middle (20,2σ)",    "price"),
        "bb_lower":         ("Bollinger lower (20,2σ)",     "price"),
        "volatility_pct":   ("Annualised volatility",       "%"),
        "max_drawdown_pct": ("Max drawdown (1-year window)","% (negative)"),
        "trend_regime":     ("Trend regime",                None),
    }

    for key, val in indicators.items():
        if val is None:
            errors.append(f"ChartReader: {key} could not be computed (insufficient data)")
            continue
        ev_counter += 1
        desc, unit = indicator_meta.get(key, (key, None))
        new_evidence.append(
            Evidence(
                id=f"E{ev_counter}",
                type="technical",
                source="indicators.py",
                date=last_date,  # type: ignore[arg-type]
                value_or_text=val if not isinstance(val, float) else round(val, 4),
                unit=unit,
                description=desc,
            )
        )

    # ── 4. LLM interpretation (optional) ─────────────────────────────────────
    indicator_text = "\n".join(
        f"  {k}: {v}" for k, v in indicators.items() if v is not None
    )
    user_prompt = (
        f"Ticker: {ticker}\n\n"
        f"Computed indicator values:\n{indicator_text}\n\n"
        "Interpret these values. State the bias and list key signals."
    )

    llm_summary: Optional[str] = None

    if fast_client is not None:
        tech_result, llm_err = call_structured(
            client=fast_client,
            model=FAST_MODEL,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=TechnicalSummary,
            step_name="ChartReader",
        )
        if llm_err:
            errors.append(f"ChartReader LLM interpretation failed: {llm_err}")
        elif tech_result:
            bias_label = f"[{tech_result.bias.upper()}] "
            signals_text = " | ".join(tech_result.key_signals)
            llm_summary = f"{bias_label}{tech_result.summary} Key signals: {signals_text}"
    else:
        errors.append("ChartReader: OPENROUTER_API_KEY not set; using fallback summary.")

    technicals = llm_summary if llm_summary else _fallback_summary(indicators)

    # ── 5. Build structured indicators snapshot for the frontend ─────────────
    # This dict is stored alongside `technicals` so the SSE layer and the
    # frontend can render a mini indicator table without parsing the text summary.
    indicators_snapshot: dict = {}
    _snap_keys = [
        "sma_50", "sma_200", "rsi_14",
        "macd_line", "macd_histogram",
        "bb_upper", "bb_lower",
        "volatility_pct", "max_drawdown_pct", "trend_regime",
    ]
    for k in _snap_keys:
        v = indicators.get(k)
        if v is not None:
            indicators_snapshot[k] = v

    # Derive a simple buy/neutral/sell signal from the computed values.
    _regime   = indicators.get("trend_regime", "sideways")
    _rsi_val  = indicators.get("rsi_14")
    _macd_h   = indicators.get("macd_histogram")
    _bull_pts = sum([
        _regime == "uptrend",
        _rsi_val is not None and 40 <= _rsi_val <= 70,   # healthy, not overbought
        _macd_h is not None and _macd_h > 0,
    ])
    _bear_pts = sum([
        _regime == "downtrend",
        _rsi_val is not None and (_rsi_val > 70 or _rsi_val < 30),
        _macd_h is not None and _macd_h < 0,
    ])
    if _bull_pts >= 2 and _bull_pts > _bear_pts:
        _signal = "bullish"
    elif _bear_pts >= 2 and _bear_pts > _bull_pts:
        _signal = "bearish"
    else:
        _signal = "neutral"
    indicators_snapshot["signal"] = _signal

    # Keep last 50 closes for the frontend sparkline (oldest first).
    # Stored as a plain list of floats — compact enough for one SSE message.
    sparkline_prices = closes[-50:] if len(closes) >= 50 else closes

    # ── 6. Trace ──────────────────────────────────────────────────────────────
    n_computed = sum(1 for v in indicators.values() if v is not None)
    trace_entry = AgentCall(
        agent="ChartReader",
        timestamp=timestamp,
        input_summary=f"ticker={ticker}, bars={len(closes)}",
        output_summary=(
            f"indicators_computed={n_computed}, "
            f"new_evidence={len(new_evidence) - initial_ev_count}, "
            f"signal={_signal}, "
            f"llm={'yes' if llm_summary else 'fallback'}"
        ),
    )
    log.info("ChartReader: %s", trace_entry.output_summary)

    return {
        "evidence_pack":        new_evidence,
        "technicals":           technicals,
        "indicators_snapshot":  indicators_snapshot,
        "sparkline_prices":     sparkline_prices,
        "fetch_errors":         errors,
        "trace":                state.trace + [trace_entry],
        "reachable_sources":    {**state.reachable_sources, "ChartReader": reachable},
    }
