"""
tests/test_market.py
--------------------
Unit tests for app/tools/market.py.

All yfinance calls are mocked — no network access.

Cases covered:
  1. Normal data — all tickers return valid prices.
  2. One symbol missing data — that ticker lands in "errors", rest succeed.
  3. Whole fetch failing — live fetch raises, falls back to snapshot.
  4. No snapshot and no data — returns errors list, not a crash or empty response.
  5. Scheduler start/stop — does not crash.
  6. GET /market/today — integration test via TestClient.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_fast_info(price: float | None = 150.0, prev_close: float = 145.0,
                    market_cap: float = 2e12, volume: float = 50_000_000,
                    currency: str = "USD") -> MagicMock:
    """Return a MagicMock that looks like yfinance Ticker.fast_info."""
    info = MagicMock()
    info.last_price      = price
    info.previous_close  = prev_close
    info.market_cap      = market_cap
    info.three_month_average_volume = volume
    info.currency        = currency
    info.quote_type      = "EQUITY"
    return info


def _mock_ticker(fast_info: MagicMock) -> MagicMock:
    t = MagicMock()
    t.fast_info = fast_info
    return t


# ── Case 1: normal data ────────────────────────────────────────────────────────

class TestBuildTodayNormal:
    def test_returns_all_tickers_with_prices(self):
        """When every ticker returns valid data, stocks list is fully populated."""
        from app.tools.market import WATCHLIST, build_today

        good_ticker = _mock_ticker(_make_fast_info(price=100.0, prev_close=98.0))

        with patch("yfinance.Ticker", return_value=good_ticker):
            result = build_today()

        assert result["stale"] is False
        assert len(result["stocks"]) == len(WATCHLIST)
        assert result["errors"] == []

        first = result["stocks"][0]
        assert first["price"] == 100.0
        # change_pct = (100 - 98) / 98 * 100 ≈ 2.04
        assert first["change_pct"] == pytest.approx(2.04, abs=0.01)

    def test_generated_at_is_iso_string(self):
        from app.tools.market import build_today
        good = _mock_ticker(_make_fast_info())
        with patch("yfinance.Ticker", return_value=good):
            result = build_today()
        assert isinstance(result["generated_at"], str)
        assert "T" in result["generated_at"]   # ISO-8601 contains 'T'

    def test_label_mentions_delayed(self):
        from app.tools.market import build_today
        good = _mock_ticker(_make_fast_info())
        with patch("yfinance.Ticker", return_value=good):
            result = build_today()
        assert "delayed" in result["label"].lower()


# ── Case 2: one symbol missing data ───────────────────────────────────────────

class TestBuildTodayPartialFailure:
    def test_missing_ticker_lands_in_errors(self):
        """A ticker that returns price=None is recorded in errors, not stocks."""
        from app.tools.market import WATCHLIST, build_today

        no_price  = _mock_ticker(_make_fast_info(price=None))
        has_price = _mock_ticker(_make_fast_info(price=100.0))

        call_count = [0]

        def side_effect(ticker_sym):
            call_count[0] += 1
            # First ticker returns no price; the rest return valid data
            return no_price if call_count[0] == 1 else has_price

        with patch("yfinance.Ticker", side_effect=side_effect):
            result = build_today()

        assert len(result["errors"]) == 1
        assert WATCHLIST[0] in result["errors"][0]
        assert len(result["stocks"]) == len(WATCHLIST) - 1

    def test_exception_per_ticker_lands_in_errors(self):
        """A ticker that raises is caught and recorded in errors."""
        from app.tools.market import WATCHLIST, build_today

        good = _mock_ticker(_make_fast_info())

        call_count = [0]

        def side_effect(ticker_sym):
            call_count[0] += 1
            if call_count[0] == 2:
                raise RuntimeError("network timeout")
            return good

        with patch("yfinance.Ticker", side_effect=side_effect):
            result = build_today()

        assert any("network timeout" in e for e in result["errors"])
        assert len(result["stocks"]) == len(WATCHLIST) - 1


# ── Case 3: whole fetch failing — falls back to snapshot ──────────────────────

class TestGetMarketTodayFallback:
    def _write_snapshot(self, tmp_path: Path, stocks: list) -> None:
        snap = {
            "generated_at": "2024-01-01T16:00:00+00:00",
            "label": "Delayed prices",
            "stocks": stocks,
            "errors": [],
            "stale": False,
        }
        snap_path = tmp_path / "market_snapshot.json"
        snap_path.write_text(json.dumps(snap))

    def test_falls_back_to_snapshot_when_live_fails(self, tmp_path):
        """If live fetch raises, snapshot is returned with stale=True."""
        from app.tools import market as market_mod

        self._write_snapshot(tmp_path, [{"ticker": "AAPL", "price": 189.0}])

        with patch.object(market_mod, "SNAPSHOT_PATH", tmp_path / "market_snapshot.json"), \
             patch.object(market_mod, "build_today", side_effect=RuntimeError("yf down")):
            result = market_mod.get_market_today()

        assert result["stale"] is True
        assert result["snapshot_time"] == "2024-01-01T16:00:00+00:00"
        assert result["stocks"][0]["ticker"] == "AAPL"
        assert "live_error" in result

    def test_stale_label_present_in_fallback(self, tmp_path):
        from app.tools import market as market_mod
        self._write_snapshot(tmp_path, [])
        with patch.object(market_mod, "SNAPSHOT_PATH", tmp_path / "market_snapshot.json"), \
             patch.object(market_mod, "build_today", side_effect=Exception("fail")):
            result = market_mod.get_market_today()
        assert result["stale"] is True


# ── Case 4: no snapshot and no data ───────────────────────────────────────────

class TestGetMarketTodayNoData:
    def test_returns_errors_list_not_crash(self, tmp_path):
        """With no live data and no snapshot, return errors list gracefully."""
        from app.tools import market as market_mod

        nonexistent = tmp_path / "does_not_exist.json"

        with patch.object(market_mod, "SNAPSHOT_PATH", nonexistent), \
             patch.object(market_mod, "build_today", side_effect=RuntimeError("total failure")):
            result = market_mod.get_market_today()

        assert isinstance(result, dict)
        assert result["stocks"] == []
        assert len(result["errors"]) >= 1
        assert any("total failure" in e for e in result["errors"])
        assert result["stale"] is False   # not stale — there's no old data

    def test_no_crash_on_corrupt_snapshot(self, tmp_path):
        """Corrupt snapshot file is treated as missing."""
        from app.tools import market as market_mod

        bad_snap = tmp_path / "market_snapshot.json"
        bad_snap.write_text("NOT JSON {{{{")

        with patch.object(market_mod, "SNAPSHOT_PATH", bad_snap), \
             patch.object(market_mod, "build_today", side_effect=RuntimeError("fail")):
            result = market_mod.get_market_today()

        assert isinstance(result, dict)
        assert result["stocks"] == []


# ── Case 5: all-errors means fallback triggered ────────────────────────────────

class TestAllTickersError:
    def test_all_errors_triggers_fallback(self, tmp_path):
        """
        If build_today returns stocks=[] and non-empty errors, get_market_today
        should treat it as a fetch failure and fall back to the snapshot.
        """
        from app.tools import market as market_mod

        snap = {
            "generated_at": "2024-06-01T16:00:00+00:00",
            "label": "Delayed prices",
            "stocks": [{"ticker": "BACKUP"}],
            "errors": [],
            "stale": False,
        }
        snap_path = tmp_path / "market_snapshot.json"
        snap_path.write_text(json.dumps(snap))

        all_errors_result = {
            "generated_at": "now",
            "label": "Delayed prices",
            "stocks": [],
            "errors": ["AAPL: failed", "MSFT: failed"],
            "stale": False,
        }

        with patch.object(market_mod, "SNAPSHOT_PATH", snap_path), \
             patch.object(market_mod, "build_today", return_value=all_errors_result):
            result = market_mod.get_market_today()

        assert result["stale"] is True
        assert result["stocks"][0]["ticker"] == "BACKUP"


# ── Case 6: scheduler start/stop ──────────────────────────────────────────────

class TestScheduler:
    def test_start_and_stop_do_not_crash(self):
        """Scheduler can be started and stopped without errors."""
        import app.scheduler as sched
        # Patch APScheduler so no real thread is started
        with patch("app.scheduler.BackgroundScheduler") as mock_sched_cls:
            mock_instance = MagicMock()
            mock_instance.running = False
            mock_sched_cls.return_value = mock_instance

            sched._scheduler = None   # reset module state
            sched.start()
            mock_instance.start.assert_called_once()

            mock_instance.running = True
            sched.stop()
            mock_instance.shutdown.assert_called_once_with(wait=False)

    def test_start_is_idempotent(self):
        """Calling start() twice does not create a second scheduler."""
        import app.scheduler as sched
        with patch("app.scheduler.BackgroundScheduler") as mock_sched_cls:
            mock_instance = MagicMock()
            mock_instance.running = True   # already running after first call
            mock_sched_cls.return_value = mock_instance

            # Simulate first start
            sched._scheduler = mock_instance
            sched.start()   # should be a no-op because running=True

            mock_instance.start.assert_not_called()


# ── Case 7: GET /market/today via TestClient ───────────────────────────────────

class TestMarketTodayRoute:
    @pytest.fixture
    def client(self, tmp_path):
        tmp_db = tmp_path / "market_test.db"
        with patch("app.auth.DB_PATH", tmp_db), \
             patch("app.scheduler.start"), \
             patch("app.scheduler.stop"):
            from app.auth import init_db
            init_db()
            from app.api import app
            from fastapi.testclient import TestClient
            with TestClient(app, raise_server_exceptions=True) as c:
                yield c

    def test_returns_200_with_valid_structure(self, client, tmp_path):
        # Patch the name that api.py imported, not the one on the module object.
        # api.py does `from app.tools.market import get_market_today` so it holds
        # its own reference; patching app.api.get_market_today replaces that binding.
        good = {"generated_at": "2024-01-01T16:00:00Z",
                "label": "Delayed prices", "stocks": [], "errors": [], "stale": False}
        with patch("app.api.get_market_today", return_value=good):
            resp = client.get("/market/today")
        assert resp.status_code == 200
        data = resp.json()
        assert "stocks" in data
        assert "stale" in data

    def test_returns_stale_flag_when_live_fails(self, client, tmp_path):
        stale = {"generated_at": None, "label": "Delayed prices",
                 "stocks": [], "errors": ["yf down"], "stale": True,
                 "snapshot_time": "2024-01-01T16:00:00Z"}
        with patch("app.api.get_market_today", return_value=stale):
            resp = client.get("/market/today")
        assert resp.status_code == 200
        assert resp.json()["stale"] is True
