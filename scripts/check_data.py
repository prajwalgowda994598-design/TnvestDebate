"""
scripts/check_data.py — validate data/listings.json and data/investors.json

Exit 0 if both files pass all checks.
Exit 1 with a human-readable error summary if any check fails.

Checks performed:
  listings.json
    ✓ No _instructions key left in the file
    ✓ Every entry in listings[] has: name, exchange, ipo_date, source_url
    ✓ ipo_date is non-empty and non-null
    ✓ source_url is non-empty and non-null

  investors.json
    ✓ No _instructions key left in the file
    ✓ Every entry in investors[] has: name, slug, quarter, source_url, holdings
    ✓ quarter is non-empty and non-null
    ✓ source_url is non-empty and non-null
    ✓ Every holding in holdings[] has: ticker, company, pct_of_portfolio
"""

import json
import sys
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
LISTINGS_PATH  = ROOT / "data" / "listings.json"
INVESTORS_PATH = ROOT / "data" / "investors.json"

errors: list[str] = []


def fail(msg: str) -> None:
    errors.append(msg)


def check_no_instructions(data: dict, filename: str) -> None:
    if "_instructions" in data:
        fail(
            f"{filename}: '_instructions' key is still present — "
            "remove it before committing real data."
        )


# ── listings.json ─────────────────────────────────────────────────────────────

def check_listings(path: Path) -> None:
    if not path.exists():
        fail(f"listings.json not found at {path}"); return

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"listings.json: JSON parse error — {exc}"); return

    check_no_instructions(data, "listings.json")

    entries = data.get("listings", [])
    if not isinstance(entries, list):
        fail("listings.json: 'listings' must be a list"); return

    required_fields = ("name", "exchange", "ipo_date", "source_url")
    non_empty       = ("ipo_date", "source_url")

    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            fail(f"listings.json[{i}]: entry is not an object"); continue
        for field in required_fields:
            if field not in entry:
                fail(f"listings.json[{i}] ('{entry.get('name', '?')}'): missing field '{field}'")
        for field in non_empty:
            val = entry.get(field)
            if val is None or str(val).strip() == "":
                fail(
                    f"listings.json[{i}] ('{entry.get('name', '?')}'): "
                    f"'{field}' is empty or null"
                )


# ── investors.json ────────────────────────────────────────────────────────────

def check_investors(path: Path) -> None:
    if not path.exists():
        fail(f"investors.json not found at {path}"); return

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"investors.json: JSON parse error — {exc}"); return

    check_no_instructions(data, "investors.json")

    entries = data.get("investors", [])
    if not isinstance(entries, list):
        fail("investors.json: 'investors' must be a list"); return

    required_investor = ("name", "slug", "quarter", "source_url", "holdings")
    non_empty_investor = ("quarter", "source_url")
    required_holding   = ("ticker", "company", "pct_of_portfolio")

    for i, inv in enumerate(entries):
        if not isinstance(inv, dict):
            fail(f"investors.json[{i}]: entry is not an object"); continue
        label = inv.get("name", f"index {i}")
        for field in required_investor:
            if field not in inv:
                fail(f"investors.json[{i}] ('{label}'): missing field '{field}'")
        for field in non_empty_investor:
            val = inv.get(field)
            if val is None or str(val).strip() == "":
                fail(f"investors.json[{i}] ('{label}'): '{field}' is empty or null")
        holdings = inv.get("holdings", [])
        if not isinstance(holdings, list):
            fail(f"investors.json[{i}] ('{label}'): 'holdings' must be a list"); continue
        for j, h in enumerate(holdings):
            if not isinstance(h, dict):
                fail(f"investors.json[{i}] ('{label}') holding[{j}]: not an object"); continue
            for field in required_holding:
                if field not in h:
                    fail(
                        f"investors.json[{i}] ('{label}') holding[{j}]: "
                        f"missing field '{field}'"
                    )


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    check_listings(LISTINGS_PATH)
    check_investors(INVESTORS_PATH)

    if errors:
        print(f"check_data: {len(errors)} error(s) found:\n")
        for e in errors:
            print(f"  ✗ {e}")
        print()
        sys.exit(1)

    print("check_data: all checks passed.")
    # Note: empty listings[] / investors[] is valid — the files have not been
    # populated yet. The script only validates structure and required fields.


if __name__ == "__main__":
    main()
