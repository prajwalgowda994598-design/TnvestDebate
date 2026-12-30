"""
app/agents/researcher.py
------------------------
The Researcher agent: fetches data from all sources and normalises everything
into a flat Evidence Pack.

Design notes:
- This is mostly deterministic Python; the LLM is NOT called here.
  (News headline dedup uses Python + optional LLM cleanup in tools/news.py.)
- Evidence IDs are assigned sequentially: E1, E2, E3, …
- Each fetch step records errors in fetch_errors; nothing raises.
- Returns a dict that LangGraph merges into GraphState.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from typing import Any

from app.cache import DataCache
from app.graph.state import AgentCall, Evidence, GraphState
from app.llm import FAST_MODEL, fast_client
from app.tools.market_data import fetch_fundamentals, fetch_price_history
from app.tools.news import fetch_headlines

log = logging.getLogger(__name__)

# Per-ticker evidence cache (seconds; 0 disables). Only complete packs are stored.
_research_cache = DataCache(ttl_sec=float(os.getenv("DATA_CACHE_TTL_SEC", "300")))


def _iso_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


class EvidenceBuilder:
    """Sequential ID generator + accumulator for Evidence items."""

    def __init__(self) -> None:
        self._counter = 0
        self.items: list[Evidence] = []

    def _next_id(self) -> str:
        self._counter += 1
        return f"E{self._counter}"

    def add(
        self,
        type: str,  # noqa: A002  (shadows built-in, but matches schema name)
        source: str,
        date_val: date,
        value_or_text: Any,
        unit: str | None = None,
        description: str = "",
    ) -> Evidence:
        ev = Evidence(
            id=self._next_id(),
            type=type,  # type: ignore[arg-type]
            source=source,
            date=date_val,
            value_or_text=value_or_text,
            unit=unit,
            description=description,
        )
        self.items.append(ev)
        return ev


def run_researcher(state: GraphState) -> dict:
    """
    LangGraph node function.

    Reads: state.ticker
    Writes: evidence_pack, fetch_errors, trace (appended)
    """
    ticker = state.ticker
    fetch_errors: list[str] = list(state.fetch_errors)

    cached = _research_cache.get(ticker)
    if cached is not None:
        cached_items, cached_errors = cached
        fetch_errors.extend(cached_errors)
        trace_entry = AgentCall(
            agent="Researcher",
            timestamp=_iso_now(),
            input_summary=f"ticker={ticker}",
            output_summary=(
                f"Evidence pack: {len(cached_items)} items (cached). "
                f"fetch_errors={len(fetch_errors)}"
            ),
            retry_number=0,
            fact_check_failures=[],
        )
        log.info("Researcher: %s", trace_entry.output_summary)
        return {
            "evidence_pack": list(cached_items),
            "fetch_errors": fetch_errors,
            "trace": state.trace + [trace_entry],
        }

    prior_error_count = len(fetch_errors)
    builder = EvidenceBuilder()

    # ── 1. Price history ──────────────────────────────────────────────────────
    price_rows, err = fetch_price_history(ticker)
    if err:
        fetch_errors.append(err)
    else:
        # Add most-recent close, 52-week metrics derived from history
        if price_rows:
            latest = price_rows[-1]
            builder.add(
                type="price",
                source="yfinance",
                date_val=latest["date"],
                value_or_text=latest["close"],
                unit="price",
                description="Latest closing price",
            )
            # 52-week range from raw history (more reliable than info field)
            closes = [r["close"] for r in price_rows]
            high_52 = max(closes)
            low_52 = min(closes)
            builder.add(
                type="price",
                source="yfinance",
                date_val=latest["date"],
                value_or_text=high_52,
                unit="price",
                description="52-week high (from price history)",
            )
            builder.add(
                type="price",
                source="yfinance",
                date_val=latest["date"],
                value_or_text=low_52,
                unit="price",
                description="52-week low (from price history)",
            )
            # 1-month and 3-month price change
            one_month_ago = latest["date"] - timedelta(days=30)
            three_months_ago = latest["date"] - timedelta(days=90)
            rows_1m = [r for r in price_rows if r["date"] >= one_month_ago]
            rows_3m = [r for r in price_rows if r["date"] >= three_months_ago]
            if rows_1m:
                chg_1m = (latest["close"] - rows_1m[0]["close"]) / rows_1m[0]["close"] * 100
                builder.add(
                    type="price",
                    source="yfinance",
                    date_val=latest["date"],
                    value_or_text=round(chg_1m, 2),
                    unit="%",
                    description="1-month price change (%)",
                )
            if rows_3m:
                chg_3m = (latest["close"] - rows_3m[0]["close"]) / rows_3m[0]["close"] * 100
                builder.add(
                    type="price",
                    source="yfinance",
                    date_val=latest["date"],
                    value_or_text=round(chg_3m, 2),
                    unit="%",
                    description="3-month price change (%)",
                )

    # ── 2. Fundamentals ───────────────────────────────────────────────────────
    fundamentals, fund_errors = fetch_fundamentals(ticker)
    fetch_errors.extend(fund_errors)

    # Determine currency for numeric fundamentals
    currency: str = str(fundamentals.get("Currency", "USD"))

    # For Indian tickers (INR currency), convert raw rupee amounts → lakh-crore
    # so the LLM can cite "₹9.05 lakh cr" and the fact-check gate matches.
    #   1 crore = 1e7 rupees  |  1 lakh crore = 1e12 rupees
    # We store the HUMAN-READABLE number and the unit string, so the gate
    # compares "9.05" against 9.05 (not against 9,045,218,951,168).
    is_inr = currency in ("INR", "inr")

    def _rupees_to_human(raw: float) -> tuple[float, str]:
        """
        Convert raw INR amount to the most readable lakh/crore scale.
        Returns (rounded_value, unit_string).
        Always uses crore (1e7) as minimum denomination to avoid very
        small numbers that the LLM rounds arbitrarily.
        """
        abs_val = abs(raw)
        if abs_val >= 1e12:          # ≥ 1 lakh crore — express as "lakh cr"
            converted = round(raw / 1e12, 2)
            return converted, "lakh cr"
        if abs_val >= 1e9:           # ≥ 100 crore — express as "crore"
            converted = round(raw / 1e7, 2)
            return converted, "cr"
        if abs_val >= 1e7:           # ≥ 1 crore
            converted = round(raw / 1e7, 4)
            return converted, "cr"
        # Smaller amounts — keep raw with currency label
        return round(raw, 2), currency

    # Labels yfinance returns as 0-1 decimals; multiply by 100 → store as %
    # Note: "Dividend Yield" is intentionally excluded — yfinance returns it
    # inconsistently (sometimes fraction, sometimes already %). Store raw and
    # let agents read the description unit "decimal fraction".
    pct_labels = {
        "Gross Margin",
        "Operating Margin",
        "Net Margin",
        "Revenue Growth (YoY)",
        "Earnings Growth (YoY)",
    }
    # Labels that are pure ratios (no unit) — also includes Dividend Yield
    # which yfinance returns inconsistently; stored as-is, described as fraction.
    ratio_labels = {
        "Trailing P/E",
        "Forward P/E",
        "Price/Book",
        "Debt/Equity",
        "Current Ratio",
        "Beta",
        "Dividend Yield",  # stored as raw decimal fraction (e.g. 0.0049 = 0.49%)
    }
    # Labels that are large monetary values (may need INR normalisation)
    money_labels = {
        "Market Cap",
        "Revenue (TTM)",
        "Free Cash Flow",
    }
    # Text labels
    text_labels = {"Sector", "Industry", "Country", "Currency", "Long Business Summary"}

    for label, value in fundamentals.items():
        if label in text_labels:
            builder.add(
                type="fundamental",
                source="yfinance",
                date_val=date.today(),
                value_or_text=str(value),
                unit=None,
                description=label,
            )
        elif label in pct_labels:
            builder.add(
                type="fundamental",
                source="yfinance",
                date_val=date.today(),
                value_or_text=round(float(value) * 100, 2),
                unit="%",
                description=label,
            )
        elif label in money_labels:
            raw_val = float(value)
            if is_inr:
                # Normalize to lakh-crore so LLM citations match stored value
                stored_val, stored_unit = _rupees_to_human(raw_val)
            else:
                stored_val, stored_unit = raw_val, currency
            builder.add(
                type="fundamental",
                source="yfinance",
                date_val=date.today(),
                value_or_text=stored_val,
                unit=stored_unit,
                description=label,
            )
        else:
            builder.add(
                type="fundamental",
                source="yfinance",
                date_val=date.today(),
                value_or_text=float(value) if isinstance(value, (int, float)) else str(value),
                unit="ratio" if label in ratio_labels else None,
                description=label,
            )

    # ── 3. News headlines ─────────────────────────────────────────────────────
    headlines, news_errors = fetch_headlines(
        ticker,
        company_name=None,  # ticker is precise enough for Google News RSS
        llm_client=fast_client,
        llm_model=FAST_MODEL,
    )
    fetch_errors.extend(news_errors)

    for h in headlines:
        builder.add(
            type="news",
            source=h["source"],
            date_val=h["date"],
            value_or_text=h["title"],
            unit=None,
            description=f"Headline: {h['title'][:60]}",
        )

    # ── Trace entry ───────────────────────────────────────────────────────────
    n_price = sum(1 for e in builder.items if e.type == "price")
    n_fund = sum(1 for e in builder.items if e.type == "fundamental")
    n_news = sum(1 for e in builder.items if e.type == "news")
    n_filing = sum(1 for e in builder.items if e.type == "filing")

    trace_entry = AgentCall(
        agent="Researcher",
        timestamp=_iso_now(),
        input_summary=f"ticker={ticker}",
        output_summary=(
            f"Evidence pack: {len(builder.items)} items "
            f"(price={n_price}, fundamental={n_fund}, news={n_news}, filing={n_filing}). "
            f"fetch_errors={len(fetch_errors)}"
        ),
        retry_number=0,
        fact_check_failures=[],
    )

    log.info("Researcher: %s", trace_entry.output_summary)

    # Cache only when the critical fetches (price + fundamentals) succeeded, so a
    # transient failure is never replayed to later runs.
    if n_price and n_fund:
        _research_cache.set(
            ticker, (list(builder.items), list(fetch_errors[prior_error_count:]))
        )

    return {
        "evidence_pack": builder.items,
        "fetch_errors": fetch_errors,
        "trace": state.trace + [trace_entry],
    }
