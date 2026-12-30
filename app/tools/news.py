"""
app/tools/news.py
-----------------
Fetches recent headlines from RSS / Google News.

Design notes:
- Primary source: Google News RSS (no API key required).
- Search queries are India-focused: "<company> NSE" / "<company> share"
- Deduplication is done entirely in Python (normalize-and-hash + rapidfuzz
  fuzzy matching).  The LLM is called as an *optional* cleanup step only if
  OPENROUTER_API_KEY is set; if the call fails, we record the error in
  fetch_errors and return the Python-deduped headlines unchanged.
- Returns a list of headline dicts ready for the Researcher to turn into
  Evidence items.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import unicodedata
from datetime import date, datetime, timezone
from typing import Optional

import feedparser
from rapidfuzz import fuzz

log = logging.getLogger(__name__)

GOOGLE_NEWS_RSS = (
    "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
)
GOOGLE_NEWS_RSS_US = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)
MAX_HEADLINES = 30  # fetch this many before dedup
KEEP_HEADLINES = 15  # keep this many after dedup
FUZZY_THRESHOLD = 85  # rapidfuzz ratio threshold for near-duplicate detection


def _is_indian_ticker(ticker: str) -> bool:
    upper = ticker.strip().upper()
    return upper.endswith(".NS") or upper.endswith(".BO")


def _clean_base_name(ticker: str, company_name: Optional[str] = None) -> str:
    base = company_name or re.sub(r"\.(NS|BO)$", "", ticker.strip(), flags=re.IGNORECASE)
    return re.sub(
        r"\s+(Ltd\.?|Limited|Inc\.?|Corp\.?|Company)\.?$",
        "",
        base,
        flags=re.IGNORECASE,
    ).strip()


def _build_india_query(ticker: str, company_name: Optional[str] = None) -> str:
    """
    Build an India-focused search query for Google News RSS.
    Prefers company name + "NSE" or "share" for better Indian market coverage.
    """
    return f"{_clean_base_name(ticker, company_name)} NSE share"


def _build_rss_url(ticker: str, company_name: Optional[str] = None) -> str:
    """Select regional Google News RSS endpoint and query for Indian vs US/global tickers."""
    if _is_indian_ticker(ticker):
        query = _build_india_query(ticker, company_name)
        return GOOGLE_NEWS_RSS.format(query=query.replace(" ", "+"))
    query = f"{_clean_base_name(ticker, company_name)} stock"
    return GOOGLE_NEWS_RSS_US.format(query=query.replace(" ", "+"))


# ── Normalisation helpers ──────────────────────────────────────────────────────


def _normalise(text: str) -> str:
    """
    Lowercase, strip punctuation/whitespace, NFKD-normalise.
    Two headlines that are near-identical after this are duplicates.
    """
    text = unicodedata.normalize("NFKD", text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def _parse_date(entry) -> date:
    """Best-effort: parse the published date from a feedparser entry."""
    for attr in ("published_parsed", "updated_parsed"):
        val = getattr(entry, attr, None)
        if val:
            try:
                return datetime(*val[:6], tzinfo=timezone.utc).date()
            except Exception:
                pass
    return date.today()


# ── Deduplication ─────────────────────────────────────────────────────────────


def _deduplicate(headlines: list[dict]) -> list[dict]:
    """
    Two-pass deduplication:
    1. Exact hash match on normalised title.
    2. Fuzzy match (rapidfuzz) to catch near-duplicates ("X rises 3%" vs "X rises 3.1%").
    Returns at most KEEP_HEADLINES items.
    """
    seen_hashes: set[str] = set()
    seen_norms: list[str] = []
    unique: list[dict] = []

    for item in headlines:
        norm = _normalise(item["title"])
        h = _sha1(norm)

        # pass 1: exact hash
        if h in seen_hashes:
            continue

        # pass 2: fuzzy match against already-kept headlines
        is_near_dup = any(
            fuzz.ratio(norm, kept) >= FUZZY_THRESHOLD for kept in seen_norms
        )
        if is_near_dup:
            continue

        seen_hashes.add(h)
        seen_norms.append(norm)
        unique.append(item)

        if len(unique) >= KEEP_HEADLINES:
            break

    return unique


# ── LLM optional cleanup ──────────────────────────────────────────────────────


def _llm_cleanup(
    headlines: list[dict],
    llm_client,  # openai.OpenAI instance or None
    model: str,
) -> tuple[list[dict], Optional[str]]:
    """
    Ask the LLM to remove any remaining noise (sponsored content, unrelated
    articles) and return the cleaned list.  Falls back to the input unchanged
    on any error, returning the error message as the second tuple element.

    This function is intentionally simple: we send the titles, get titles back,
    and re-join them with the original metadata — no complex parsing needed.
    """
    if llm_client is None:
        return headlines, None

    titles = [h["title"] for h in headlines]
    prompt = (
        "You are a financial news filter. "
        "Given this list of news headlines, remove any that are clearly "
        "sponsored content, unrelated to the company or its industry, or "
        "obvious duplicates. Return ONLY the kept headlines, one per line, "
        "exactly as written. Do not add commentary.\n\n"
        + "\n".join(f"- {t}" for t in titles)
    )
    prompt_chars = len(prompt)
    prompt_words_approx = len(prompt.split())
    try:
        t0 = time.perf_counter()
        resp = llm_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=1024,
        )
        kept_titles = set(
            line.lstrip("- ").strip()
            for line in resp.choices[0].message.content.splitlines()
            if line.strip()
        )
        cleaned = [h for h in headlines if h["title"] in kept_titles]
        # If the LLM returned garbage (empty set), fall back to input
        if not cleaned:
            elapsed = time.perf_counter() - t0
            print(
                f"[profile] News LLM cleanup: input={len(headlines)} "
                f"output={len(headlines)} removed=0 elapsed={elapsed:.1f}s "
                f"prompt_chars={prompt_chars} "
                f"prompt_words_approx={prompt_words_approx} "
                "fallback=empty"
            )
            return headlines, "LLM cleanup returned empty list; using Python-deduped"
        elapsed = time.perf_counter() - t0
        print(f"[timing] News LLM cleanup: {elapsed:.1f}s")
        print(
            f"[profile] News LLM cleanup: input={len(headlines)} "
            f"output={len(cleaned)} removed={len(headlines) - len(cleaned)} "
            f"elapsed={elapsed:.1f}s prompt_chars={prompt_chars} "
            f"prompt_words_approx={prompt_words_approx}"
        )
        return cleaned, None
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(
            f"[profile] News LLM cleanup: input={len(headlines)} "
            f"output={len(headlines)} removed=0 elapsed={elapsed:.1f}s "
            f"prompt_chars={prompt_chars} "
            f"prompt_words_approx={prompt_words_approx} "
            "fallback=error"
        )
        log.warning(
            "News LLM cleanup failed: input=%d output=%d removed=0 elapsed=%.1fs: %s",
            len(headlines),
            len(headlines),
            elapsed,
            exc,
        )
        return headlines, f"LLM news cleanup failed: {exc}"


# ── Public entry point ────────────────────────────────────────────────────────


def fetch_headlines(
    ticker: str,
    company_name: Optional[str] = None,
    llm_client=None,
    llm_model: str = "",
) -> tuple[list[dict], list[str]]:
    """
    Returns (headlines, errors).

    Each headline: {"title": str, "source": str, "url": str, "date": date}
    errors: human-readable descriptions of anything that went wrong.
    """
    t0 = time.perf_counter()
    errors: list[str] = []
    url = _build_rss_url(ticker, company_name)

    try:
        feed = feedparser.parse(url)
        if feed.bozo and not feed.entries:
            errors.append(f"RSS feed parse error for {ticker}: {feed.bozo_exception}")
            elapsed = time.perf_counter() - t0
            print(f"[timing] fetch_headlines({ticker}) failed: {elapsed:.1f}s")
            return [], errors
    except Exception as exc:
        errors.append(f"news fetch failed for {ticker}: {exc}")
        elapsed = time.perf_counter() - t0
        print(f"[timing] fetch_headlines({ticker}) failed: {elapsed:.1f}s")
        return [], errors

    raw: list[dict] = []
    for entry in feed.entries[:MAX_HEADLINES]:
        # feedparser entries support both attribute and dict-style access;
        # use getattr so our SimpleNamespace test mocks also work correctly.
        source_obj = getattr(entry, "source", None)
        source_title = (
            source_obj.get("title", "Google News")
            if hasattr(source_obj, "get")
            else getattr(source_obj, "title", "Google News")
            if source_obj is not None
            else "Google News"
        )
        raw.append(
            {
                "title": getattr(entry, "title", "").strip(),
                "source": source_title,
                "url": getattr(entry, "link", ""),
                "date": _parse_date(entry),
            }
        )

    # Python deduplication (always runs)
    deduped = _deduplicate(raw)

    # Optional LLM cleanup
    if llm_client and llm_model:
        deduped, llm_err = _llm_cleanup(deduped, llm_client, llm_model)
        if llm_err:
            errors.append(llm_err)

    elapsed = time.perf_counter() - t0
    print(f"[timing] fetch_headlines({ticker}): {elapsed:.1f}s")
    return deduped, errors
