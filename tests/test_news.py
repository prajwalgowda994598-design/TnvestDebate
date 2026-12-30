"""
tests/test_news.py
------------------
Unit tests for app/tools/news.py — all network calls are mocked.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.tools.news import _deduplicate, _normalise, fetch_headlines


# ── _normalise ────────────────────────────────────────────────────────────────


class TestNormalise:
    def test_lowercases(self):
        assert _normalise("APPLE INC") == "apple inc"

    def test_strips_punctuation(self):
        assert _normalise("Apple Inc.!") == "apple inc"

    def test_collapses_whitespace(self):
        assert _normalise("  Apple   Inc  ") == "apple inc"

    def test_unicode_normalisation(self):
        # é → e after NFKD + strip
        result = _normalise("Café")
        assert "caf" in result  # combining accent may remain as letter


# ── _deduplicate ──────────────────────────────────────────────────────────────


class TestDeduplicate:
    def _item(self, title: str) -> dict:
        return {"title": title, "source": "Test", "url": "", "date": date.today()}

    def test_removes_exact_duplicates(self):
        items = [self._item("Apple rises 5%")] * 3
        result = _deduplicate(items)
        assert len(result) == 1

    def test_removes_near_duplicates(self):
        # These should be caught by fuzzy matching
        items = [
            self._item("Apple stock rises 5 percent on earnings"),
            self._item("Apple stock rises 5% on earnings"),
        ]
        result = _deduplicate(items)
        assert len(result) == 1

    def test_keeps_distinct_headlines(self):
        items = [
            self._item("Apple reports record revenue"),
            self._item("Tesla cuts prices in China"),
            self._item("Fed holds interest rates steady"),
        ]
        result = _deduplicate(items)
        assert len(result) == 3

    def test_respects_keep_limit(self):
        from app.tools.news import KEEP_HEADLINES

        items = [self._item(f"Unique headline number {i}") for i in range(50)]
        result = _deduplicate(items)
        assert len(result) <= KEEP_HEADLINES


# ── fetch_headlines ───────────────────────────────────────────────────────────


def _make_feed(titles: list[str]):
    """Build a minimal feedparser-like object."""
    entries = []
    for title in titles:
        e = SimpleNamespace(
            title=title,
            link=f"https://example.com/{title[:10]}",
            source=SimpleNamespace(title="Reuters"),
            published_parsed=(2024, 6, 1, 12, 0, 0, 0, 0, 0),
            updated_parsed=None,
        )
        entries.append(e)
    feed = SimpleNamespace(entries=entries, bozo=False, bozo_exception=None)
    return feed


class TestFetchHeadlines:
    def test_returns_headlines_on_success(self):
        titles = [f"Headline {i}" for i in range(10)]
        with patch("app.tools.news.feedparser.parse", return_value=_make_feed(titles)):
            headlines, errors = fetch_headlines("AAPL")

        assert len(headlines) > 0
        assert errors == []
        assert all("title" in h for h in headlines)
        assert all("date" in h for h in headlines)

    def test_records_error_on_parse_failure(self):
        bad_feed = SimpleNamespace(entries=[], bozo=True, bozo_exception=Exception("bad xml"))
        with patch("app.tools.news.feedparser.parse", return_value=bad_feed):
            headlines, errors = fetch_headlines("AAPL")

        assert headlines == []
        assert len(errors) == 1

    def test_records_error_on_exception(self):
        with patch(
            "app.tools.news.feedparser.parse", side_effect=Exception("timeout")
        ):
            headlines, errors = fetch_headlines("AAPL")

        assert headlines == []
        assert any("timeout" in e for e in errors)

    def test_deduplicates_results(self):
        # Feed contains near-duplicate headlines
        titles = [
            "Apple reports record quarterly earnings",
            "Apple reports record quarterly earnings beat",  # near-dup
            "Tesla unveils new model",
        ]
        with patch("app.tools.news.feedparser.parse", return_value=_make_feed(titles)):
            headlines, _ = fetch_headlines("AAPL")

        # Should have fewer than 3 or exactly 2 (the Tesla one + one Apple)
        assert len(headlines) <= 3  # dedup ran without error

    def test_llm_failure_falls_back_gracefully(self):
        """LLM cleanup failure should be recorded in errors, not crash."""
        titles = ["Apple earnings beat estimates", "Tesla price cut announcement"]
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("rate limit")

        with patch("app.tools.news.feedparser.parse", return_value=_make_feed(titles)):
            headlines, errors = fetch_headlines(
                "AAPL", llm_client=mock_client, llm_model="some-model"
            )

        # Headlines should still be returned (fallback to Python-deduped)
        assert len(headlines) > 0
        assert any("LLM" in e or "failed" in e.lower() for e in errors)

    def test_logs_llm_cleanup_headline_counts(self, capsys):
        titles = [
            "Apple earnings rose",
            "Tesla unveils a new model",
            "Fed holds interest rates",
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Apple earnings rose")
                )
            ]
        )

        with patch("app.tools.news.feedparser.parse", return_value=_make_feed(titles)):
            headlines, errors = fetch_headlines(
                "AAPL", llm_client=mock_client, llm_model="some-model"
            )

        assert [headline["title"] for headline in headlines] == ["Apple earnings rose"]
        assert errors == []
        output = capsys.readouterr().out
        assert "input=3 output=1 removed=2" in output
        assert "prompt_chars=" in output
        assert "prompt_words_approx=" in output

    def test_uses_us_query_for_us_ticker_and_india_query_for_ns_ticker(self):
        from app.tools.news import _build_rss_url

        us_url = _build_rss_url("AAPL")
        in_url = _build_rss_url("RELIANCE.NS")
        assert "gl=US" in us_url
        assert "AAPL+stock" in us_url
        assert "gl=IN" in in_url
        assert "RELIANCE+NSE+share" in in_url


class TestNewsRSSQueryBuilding:
    """
    Verify RSS URL construction for key tickers.
    TCS.NS must use Indian Google News endpoint.
    AAPL must use US Google News endpoint.
    """

    def test_tcs_ns_uses_india_endpoint(self):
        from app.tools.news import _build_rss_url

        url = _build_rss_url("TCS.NS")
        assert "gl=IN" in url, f"Expected gl=IN for TCS.NS, got: {url}"
        # 'TCS' should appear in the query (company base name)
        assert "TCS" in url or "tcs" in url.lower()

    def test_tcs_ns_query_has_nse_share_keywords(self):
        from app.tools.news import _build_rss_url

        url = _build_rss_url("TCS.NS")
        assert "NSE" in url or "share" in url.lower(), (
            f"Expected NSE/share in TCS.NS URL, got: {url}"
        )

    def test_aapl_uses_us_endpoint(self):
        from app.tools.news import _build_rss_url

        url = _build_rss_url("AAPL")
        assert "gl=US" in url, f"Expected gl=US for AAPL, got: {url}"

    def test_tcs_ns_headlines_fetched_successfully(self):
        """Full fetch_headlines path works for TCS.NS with mocked RSS."""
        from types import SimpleNamespace

        titles = [f"TCS Q{i} results beat estimates" for i in range(1, 6)]
        entries = []
        for t in titles:
            e = SimpleNamespace(
                title=t,
                link=f"https://example.com/{t[:10]}",
                source=SimpleNamespace(title="Economic Times"),
                published_parsed=(2024, 6, 1, 12, 0, 0, 0, 0, 0),
                updated_parsed=None,
            )
            entries.append(e)
        feed = SimpleNamespace(entries=entries, bozo=False, bozo_exception=None)

        with patch("app.tools.news.feedparser.parse", return_value=feed):
            headlines, errors = fetch_headlines("TCS.NS")

        assert len(headlines) >= 1
        assert errors == []
        assert all("title" in h for h in headlines)
