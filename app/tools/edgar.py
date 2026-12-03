"""
app/tools/edgar.py
------------------
Fetches 10-K / 10-Q filing excerpts from SEC EDGAR full-text search.

Design notes:
- Only attempted for US tickers (no .NS / .BO suffix).
- Requires EDGAR_USER_AGENT in .env (SEC ToS: "AppName/1.0 contact@email").
- Returns up to MAX_EXCERPTS short text snippets from the most recent filing.
- On any error (network, missing filing, Indian ticker), records the reason
  in the returned error list and returns an empty excerpts list.
- We fetch the filing index via the EDGAR full-text search API, then grab
  the first item document and slice it into chunks — no HTML parsing library
  required, just regex stripping.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import date
from typing import Optional

import requests

log = logging.getLogger(__name__)

EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q={cik_or_ticker}&dateRange=custom&startdt={start}&enddt={end}&forms={form}"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_DOC_BASE = "https://www.sec.gov/Archives/edgar/data"

MAX_EXCERPTS = 5
EXCERPT_CHARS = 800  # characters per chunk

# Indian market suffixes — skip EDGAR entirely for these
INDIAN_SUFFIXES = (".NS", ".BO")


def _user_agent() -> str:
    # Honour both USER_AGENT (Phase 1 docs) and EDGAR_USER_AGENT (legacy)
    ua = (
        os.getenv("USER_AGENT")
        or os.getenv("EDGAR_USER_AGENT")
        or "InvestDebate/1.0 example@example.com"
    )
    return ua


def _is_indian_ticker(ticker: str) -> bool:
    return any(ticker.upper().endswith(s) for s in INDIAN_SUFFIXES)


def _strip_html(text: str) -> str:
    """Very lightweight HTML tag stripper — good enough for filing excerpts."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _get_cik(ticker: str) -> tuple[Optional[int], Optional[str]]:
    """Resolve a US ticker to a CIK via EDGAR company search."""
    url = f"https://www.sec.gov/cgi-bin/browse-edgar?company=&CIK={ticker}&type=10-K&dateb=&owner=include&count=5&search_text=&action=getcompany&output=atom"
    try:
        resp = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=10)
        resp.raise_for_status()
        # The atom feed embeds the CIK in the entity-id tag
        m = re.search(r"CIK=(\d+)", resp.text)
        if m:
            return int(m.group(1)), None
        return None, f"CIK not found in EDGAR response for {ticker}"
    except Exception as exc:
        return None, f"EDGAR CIK lookup failed for {ticker}: {exc}"


def _get_recent_filing_url(
    cik: int, form: str
) -> tuple[Optional[str], Optional[date], Optional[str]]:
    """Return (url, filing_date, error) for the most recent matching filing."""
    try:
        url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
        resp = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        acc_nums = filings.get("accessionNumber", [])
        docs_list = filings.get("primaryDocument", [])
        filing_dates = filings.get("filingDate", [])

        for idx, (form_type, acc, doc) in enumerate(zip(forms, acc_nums, docs_list)):
            if form_type == form:
                acc_clean = acc.replace("-", "")
                doc_url = f"{EDGAR_DOC_BASE}/{cik}/{acc_clean}/{doc}"
                fdate: Optional[date] = None
                if idx < len(filing_dates) and filing_dates[idx]:
                    try:
                        fdate = date.fromisoformat(filing_dates[idx])
                    except ValueError:
                        fdate = None
                return doc_url, fdate, None

        return None, None, f"No {form} filing found in EDGAR submissions for CIK {cik}"
    except Exception as exc:
        return None, None, f"EDGAR submissions lookup failed for CIK {cik}: {exc}"


def fetch_filing_excerpts(
    ticker: str,
    form: str = "10-K",
) -> tuple[list[dict], list[str]]:
    """
    Returns (excerpts, errors).

    Each excerpt: {"date": date, "form": str, "text": str}
    errors: list of human-readable failure descriptions.
    """
    t0 = time.perf_counter()
    errors: list[str] = []

    if _is_indian_ticker(ticker):
        errors.append(
            f"EDGAR filings skipped for {ticker}: Indian tickers (.NS/.BO) "
            "are not listed on SEC EDGAR."
        )
        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_filing_excerpts({ticker}) skipped: {elapsed:.1f}s")
        return [], errors

    cik, err = _get_cik(ticker)
    if err:
        errors.append(err)
        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_filing_excerpts({ticker}) failed: {elapsed:.1f}s")
        return [], errors

    filing_url, filing_date, err = _get_recent_filing_url(cik, form)
    if err:
        errors.append(err)
        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_filing_excerpts({ticker}) failed: {elapsed:.1f}s")
        return [], errors

    try:
        resp = requests.get(
            filing_url, headers={"User-Agent": _user_agent()}, timeout=20
        )
        resp.raise_for_status()
        clean = _strip_html(resp.text)

        # Slice into chunks; take first MAX_EXCERPTS non-trivial chunks
        chunks = [
            clean[i : i + EXCERPT_CHARS].strip()
            for i in range(0, len(clean), EXCERPT_CHARS)
        ]
        excerpts = []
        for chunk in chunks:
            if len(chunk) > 100:  # skip nearly-empty chunks
                excerpts.append(
                    {
                        "date": filing_date or date.today(),
                        "form": form,
                        "text": chunk,
                    }
                )
            if len(excerpts) >= MAX_EXCERPTS:
                break

        if not excerpts:
            errors.append(f"EDGAR {form} document was empty after parsing for {ticker}")

        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_filing_excerpts({ticker}): {elapsed:.1f}s")
        return excerpts, errors

    except Exception as exc:
        errors.append(f"EDGAR document fetch failed for {ticker}: {exc}")
        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_filing_excerpts({ticker}) failed: {elapsed:.1f}s")
        return [], errors
