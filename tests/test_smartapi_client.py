"""Tests for app/tools/smartapi_client.py and its hook in market_data (all mocked)."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.tools import smartapi_client as sa
from app.tools.market_data import fetch_price_history

_ENV = {
    "SMARTAPI_API_KEY": "k",
    "SMARTAPI_CLIENT_CODE": "A123",
    "SMARTAPI_PIN": "1234",
    "SMARTAPI_TOTP_SECRET": "JBSWY3DPEHPK3PXP",
}
_CANDLES = [
    ["2024-01-03T00:00:00+05:30", 101, 106, 99, 103, 2000],
    ["2024-01-02T00:00:00+05:30", 100, 105, 98, 102, 1000],
]
_SCRIPS = [
    {"exch_seg": "NSE", "symbol": "RELIANCE-EQ", "token": "2885"},
    {"exch_seg": "NSE", "symbol": "RELIANCE-BE", "token": "9999"},
    {"exch_seg": "BSE", "symbol": "RELIANCE", "token": "1111"},
    {"exch_seg": "NSE", "symbol": "M&M-EQ", "token": "2031"},
]


class _FakeConn:
    instances: list["_FakeConn"] = []
    candle_responses: list = []

    def __init__(self, api_key):
        self.api_key = api_key
        self.params = None
        _FakeConn.instances.append(self)

    def generateSession(self, code, pin, totp):
        return {"status": True, "data": {}}

    def getCandleData(self, params):
        self.params = params
        if _FakeConn.candle_responses:
            return _FakeConn.candle_responses.pop(0)
        return {"status": True, "data": _CANDLES}


class _FakePyotp:
    class TOTP:
        def __init__(self, secret):
            pass

        def now(self):
            return "123456"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    sa._reset_state()
    _FakeConn.instances = []
    _FakeConn.candle_responses = []
    monkeypatch.setattr(sa, "_TOKEN_CACHE_PATH", tmp_path / "tokens.json")
    yield
    sa._reset_state()


@pytest.fixture
def configured(monkeypatch):
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    with patch.object(sa, "_load_sdk", return_value=(_FakeConn, _FakePyotp)), \
         patch.object(sa, "_download_scrip_master", return_value=_SCRIPS) as dl:
        yield dl


START, END = date(2024, 1, 1), date(2024, 1, 5)


def test_not_configured_does_nothing():
    with patch.object(sa, "_load_sdk", side_effect=AssertionError("must not load SDK")):
        rows, err = sa.fetch_daily_candles("RELIANCE.NS", START, END)
    assert rows == [] and "not configured" in err
    assert sa.is_configured() is False


def test_partially_configured_is_off(monkeypatch):
    monkeypatch.setenv("SMARTAPI_API_KEY", "k")
    assert sa.is_configured() is False


def test_success_shape_and_request(configured):
    rows, err = sa.fetch_daily_candles("RELIANCE.NS", START, END)
    assert err is None
    assert [r["date"] for r in rows] == [date(2024, 1, 2), date(2024, 1, 3)]  # sorted
    assert rows[0] == {
        "date": date(2024, 1, 2), "open": 100.0, "high": 105.0,
        "low": 98.0, "close": 102.0, "volume": 1000,
    }
    params = _FakeConn.instances[0].params
    assert params["symboltoken"] == "2885"      # -EQ series, not -BE or BSE
    assert params["exchange"] == "NSE" and params["interval"] == "ONE_DAY"
    assert params["fromdate"] == "2024-01-01 09:00" and params["todate"] == "2024-01-05 15:30"


def test_bare_symbol_and_special_chars(configured):
    sa.fetch_daily_candles("M&M", START, END)
    assert _FakeConn.instances[0].params["symboltoken"] == "2031"


def test_bse_is_unsupported_without_login(configured):
    rows, err = sa.fetch_daily_candles("RELIANCE.BO", START, END)
    assert rows == [] and "BSE" in err
    assert _FakeConn.instances == []


def test_unknown_symbol(configured):
    rows, err = sa.fetch_daily_candles("NOSUCH.NS", START, END)
    assert rows == [] and "NOSUCH" in err


def test_login_failure_is_reported_and_cooled_down(configured):
    class Bad(_FakeConn):
        def generateSession(self, *a):
            return {"status": False, "message": "bad pin"}

    with patch.object(sa, "_load_sdk", return_value=(Bad, _FakePyotp)):
        r1 = sa.fetch_daily_candles("RELIANCE", START, END)
        n = len(_FakeConn.instances)
        r2 = sa.fetch_daily_candles("RELIANCE", START, END)
    assert r1[0] == [] and "login" in r1[1]
    assert r2[0] == []
    assert len(_FakeConn.instances) == n   # cooldown: no second login attempt


def test_relogin_after_rejected_request(configured):
    _FakeConn.candle_responses = [{"status": False, "message": "Invalid Token"}]
    rows, err = sa.fetch_daily_candles("RELIANCE", START, END)
    assert err is None and len(rows) == 2
    assert len(_FakeConn.instances) == 2    # logged in again


def test_empty_candles_is_an_error(configured):
    _FakeConn.candle_responses = [{"status": True, "data": []}]
    rows, err = sa.fetch_daily_candles("RELIANCE", START, END)
    assert rows == [] and "no candles" in err
    assert len(_FakeConn.instances) == 1    # not a session problem → no re-login


def test_malformed_candles_are_skipped(configured):
    _FakeConn.candle_responses = [{"status": True, "data": [["bad"], *_CANDLES]}]
    rows, _ = sa.fetch_daily_candles("RELIANCE", START, END)
    assert len(rows) == 2


def test_token_map_uses_disk_cache(configured):
    sa.fetch_daily_candles("RELIANCE", START, END)
    sa._reset_state()
    configured.side_effect = AssertionError("should read the disk cache")
    rows, err = sa.fetch_daily_candles("RELIANCE", START, END)
    assert err is None and rows


def test_scrip_master_failure_falls_back_cleanly(configured):
    configured.side_effect = RuntimeError("down")
    rows, err = sa.fetch_daily_candles("RELIANCE", START, END)
    assert rows == [] and "instrument list" in err
    configured.reset_mock()
    sa.fetch_daily_candles("RELIANCE", START, END)
    configured.assert_not_called()          # cooldown: no re-download


# ── market_data integration ───────────────────────────────────────────────────

def _yf_df() -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp("2024-01-02")])
    return pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [10]}, index=idx
    )


def test_market_data_unconfigured_never_calls_smartapi():
    tk = MagicMock()
    tk.history.return_value = _yf_df()
    with patch("app.tools.market_data.smartapi_client.fetch_daily_candles") as fake, \
         patch("app.tools.market_data.yf.Ticker", return_value=tk):
        rows, err = fetch_price_history("TCS.NS")
    fake.assert_not_called()
    assert err is None and rows[0]["close"] == 1.5


def test_market_data_prefers_smartapi_when_configured(monkeypatch):
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    sa_rows = [{"date": date(2024, 1, 2), "open": 1.0, "high": 2.0, "low": 0.5,
                "close": 9.9, "volume": 5}]
    with patch("app.tools.market_data.smartapi_client.fetch_daily_candles",
               return_value=(sa_rows, None)), \
         patch("app.tools.market_data.yf.Ticker", side_effect=AssertionError("yf not needed")):
        rows, err = fetch_price_history("TCS.NS")
    assert err is None and rows == sa_rows


def test_market_data_falls_back_to_yfinance_on_smartapi_failure(monkeypatch):
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    tk = MagicMock()
    tk.history.return_value = _yf_df()
    with patch("app.tools.market_data.smartapi_client.fetch_daily_candles",
               return_value=([], "SmartAPI: login unavailable")), \
         patch("app.tools.market_data.yf.Ticker", return_value=tk):
        rows, err = fetch_price_history("TCS.NS")
    assert err is None and rows[0]["close"] == 1.5


def test_login_sends_client_code_pin_and_totp(configured):
    calls = []

    class Rec(_FakeConn):
        def generateSession(self, code, pin, totp):
            calls.append((code, pin, totp))
            return {"status": True}

    with patch.object(sa, "_load_sdk", return_value=(Rec, _FakePyotp)):
        rows, err = sa.fetch_daily_candles("RELIANCE", START, END)
    assert err is None and rows
    assert calls == [("A123", "1234", "123456")]


def test_missing_sdk_falls_back_cleanly(configured):
    with patch.object(sa, "_load_sdk", side_effect=ImportError("no SmartApi")):
        rows, err = sa.fetch_daily_candles("RELIANCE", START, END)
    assert rows == [] and "login" in err


def test_market_data_stops_smartapi_at_yesterday_like_yfinance(monkeypatch):
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    sa_rows = [{"date": date(2024, 1, 2), "open": 1.0, "high": 2.0, "low": 0.5,
                "close": 1.5, "volume": 5}]
    with patch("app.tools.market_data.smartapi_client.fetch_daily_candles",
               return_value=(sa_rows, None)) as fake:
        fetch_price_history("TCS.NS")
    assert fake.call_args.args[2] == date.today() - timedelta(days=1)
