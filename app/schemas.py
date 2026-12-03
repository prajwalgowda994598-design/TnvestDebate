"""
app/schemas.py
--------------
Pydantic v2 models for the InvestDebate data layer.

These are the canonical schema types used by the Researcher and downstream agents.
They shadow (and import from) the full GraphState definitions so the data layer
can be used standalone without pulling in the whole LangGraph graph.

Evidence ID format: sequential "E1", "E2", "E3", … assigned by EvidencePack.add().

Numeric tolerance for fact-checking: ±2 % for all numbers (prices, ratios, percentages).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field, PrivateAttr

# Re-export the canonical types from graph.state so callers can use either path.
from app.graph.state import (  # noqa: F401 — intentional re-export
    AgentCall,
    AnalystBrief,
    Evidence,
    EvidenceType,
    FundamentalsBrief,
    NewsBrief,
    SentimentBrief,
)

# ── Numeric tolerance for fact-checking ───────────────────────────────────────

FACT_CHECK_TOLERANCE = 0.02  # ±2 %


def within_tolerance(a: float, b: float, tol: float = FACT_CHECK_TOLERANCE) -> bool:
    """
    Return True if ``a`` and ``b`` agree within ``tol`` (relative to ``b``).

    Both values must be finite floats.  Returns False when ``b`` is zero
    (avoid division-by-zero; treat zero-baseline as exact match required).
    """
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= tol


# ── EvidencePack ──────────────────────────────────────────────────────────────


class EvidencePack(BaseModel):
    """
    Container for all Evidence atoms collected during one Researcher run.

    Usage::

        pack = EvidencePack(ticker="AAPL")
        ev = pack.add(type="price", source="yfinance", date_val=date.today(),
                      value_or_text=182.5, unit="USD", description="Latest close")
        print(pack.items)         # list[Evidence]
        print(pack.fetch_errors)  # list[str]

    Evidence IDs are sequential within the pack: E1, E2, E3, …
    """

    ticker: str
    items: list[Evidence] = Field(default_factory=list)
    fetch_errors: list[str] = Field(default_factory=list)

    # Internal counter — excluded from serialisation via PrivateAttr.
    # Pydantic v2 PrivateAttr fields are not included in model_dump / model_json.
    _counter: int = PrivateAttr(default=0)

    def model_post_init(self, __context: Any) -> None:
        # Sync counter to the length of any items passed at construction time
        # (supports deserialisation round-trips).
        self._counter = len(self.items)

    def _next_id(self) -> str:
        self._counter += 1
        return f"E{self._counter}"

    def add(
        self,
        type: str,  # noqa: A002
        source: str,
        date_val: date,
        value_or_text: Any,
        unit: Optional[str] = None,
        description: str = "",
    ) -> Evidence:
        """Create an Evidence item, assign the next sequential ID, and append it."""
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

    def record_error(self, msg: str) -> None:
        """Append a human-readable fetch error."""
        self.fetch_errors.append(msg)

    def by_type(self, evidence_type: EvidenceType) -> list[Evidence]:
        """Return all items of a given type."""
        return [e for e in self.items if e.type == evidence_type]

    def __len__(self) -> int:
        return len(self.items)
