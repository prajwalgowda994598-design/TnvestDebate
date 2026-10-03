"""
app/tools/listings.py
---------------------
Reads hand-maintained JSON data files for listings and investor holdings.

Why hand-maintained?
  NSE and BSE have no official free API. Scraping unofficial endpoints is
  explicitly out of scope. Instead, data is maintained by the developer and
  committed to the repo — see data/listings.json and data/investors.json.

Data honesty rules (enforced by scripts/check_data.py):
  - Every listing entry must have a source URL and an IPO date.
  - Every investor holding must have a quarter, a source URL, and a note
    that holdings are disclosed position data — NOT a recommendation.

Returns
-------
get_listings() → {
    "listings": [...],
    "last_updated": "YYYY-MM-DD or null",
    "disclaimer": "...",
    "empty": true/false
}

get_investors() → {
    "investors": [...],
    "last_updated": "YYYY-MM-DD or null",
    "disclaimer": "...",
    "empty": true/false
}
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

_DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent.parent / "data"))
_LISTINGS_PATH  = _DATA_DIR / "listings.json"
_INVESTORS_PATH = _DATA_DIR / "investors.json"

_DISCLAIMER = (
    "Educational software only — not financial advice. "
    "Investor holdings are publicly disclosed position data for a past quarter; "
    "they do not reflect current positions and are not a recommendation to buy or sell."
)


def _load_json(path: Path, key: str) -> dict:
    """Load a JSON data file; return an empty-state dict if missing or invalid."""
    if not path.exists():
        return {key: [], "last_updated": None, "disclaimer": _DISCLAIMER, "empty": True}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get(key, [])
        return {
            key:          items,
            "last_updated": data.get("last_updated"),
            "disclaimer": _DISCLAIMER,
            "empty":      len(items) == 0,
        }
    except Exception as exc:
        log.warning("Failed to load %s: %s", path, exc)
        return {key: [], "last_updated": None, "disclaimer": _DISCLAIMER,
                "empty": True, "error": str(exc)}


def get_listings() -> dict:
    """Return new listings data from data/listings.json."""
    return _load_json(_LISTINGS_PATH, "listings")


def get_investors() -> dict:
    """Return top investor holdings from data/investors.json."""
    return _load_json(_INVESTORS_PATH, "investors")
