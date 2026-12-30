"""
app/tools/smartapi_client.py
----------------------------
Optional Angel One SmartAPI source for daily NSE price history.

Off unless ALL of these env vars are set (read at call time, never at import):

    SMARTAPI_API_KEY       app API key from the Angel One SmartAPI portal
    SMARTAPI_CLIENT_CODE   your Angel One client code (login id)
    SMARTAPI_PIN           your Angel One MPIN / password
    SMARTAPI_TOTP_SECRET   the base32 secret shown when enabling TOTP

Optional dependencies (imported lazily, so the app runs without them):

    pip install smartapi-python pyotp

Scope: NSE equity daily candles only. BSE (.BO) tickers and anything that
fails here fall back to yfinance in market_data.fetch_price_history.
Fundamentals are NOT served from here.

Never raises: every public function returns (value, error_message).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
_DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent.parent / "data"))
_TOKEN_CACHE_PATH = _DATA_DIR / ".smartapi_tokens.json"
_TOKEN_CACHE_TTL_SEC = 24 * 3600     # instrument tokens change rarely
_FAILURE_COOLDOWN_SEC = 60           # don't hammer login after a failure
_MAP_FAILURE_COOLDOWN_SEC = 300      # same for the (large) scrip-master download

_REQUIRED_ENV = (
    "SMARTAPI_API_KEY",
    "SMARTAPI_CLIENT_CODE",
    "SMARTAPI_PIN",
    "SMARTAPI_TOTP_SECRET",
)

_lock = threading.Lock()
_map_lock = threading.Lock()
_client: Any = None
_login_failed_at: float = float("-inf")
_token_map: Optional[dict[str, str]] = None
_map_failed_at: float = float("-inf")


def _reset_state() -> None:
    """Forget the session and token map (used by tests)."""
    global _client, _login_failed_at, _token_map, _map_failed_at
    _client = None
    _login_failed_at = float("-inf")
    _token_map = None
    _map_failed_at = float("-inf")


def is_configured() -> bool:
    """True only when every SMARTAPI_* credential is set and non-blank."""
    return all(os.getenv(name, "").strip() for name in _REQUIRED_ENV)


def _load_sdk():
    """Seam for tests. Raises ImportError when the optional packages are absent."""
    from SmartApi import SmartConnect  # type: ignore[import-not-found]
    import pyotp  # type: ignore[import-not-found]

    return SmartConnect, pyotp


# ── Session ───────────────────────────────────────────────────────────────────

def _get_session() -> Any:
    """Return a logged-in SmartConnect, or None (login is cooled down after a failure)."""
    global _client, _login_failed_at
    with _lock:
        if _client is not None:
            return _client
        if time.monotonic() - _login_failed_at < _FAILURE_COOLDOWN_SEC:
            return None
        try:
            smart_connect, pyotp = _load_sdk()
            conn = smart_connect(api_key=os.environ["SMARTAPI_API_KEY"].strip())
            totp = pyotp.TOTP(os.environ["SMARTAPI_TOTP_SECRET"].strip()).now()
            resp = conn.generateSession(
                os.environ["SMARTAPI_CLIENT_CODE"].strip(),
                os.environ["SMARTAPI_PIN"].strip(),
                totp,
            )
            if not (resp and resp.get("status")):
                raise RuntimeError(f"login rejected: {(resp or {}).get('message', 'unknown')}")
        except Exception as exc:  # noqa: BLE001 — any SDK/network failure → fall back
            _login_failed_at = time.monotonic()
            log.warning("SmartAPI login failed (%s): %s", type(exc).__name__, exc)
            return None
        _client = conn
        log.info("SmartAPI session established")
        return _client


def _drop_session() -> None:
    global _client
    with _lock:
        _client = None


# ── Symbol → instrument token ─────────────────────────────────────────────────

def _download_scrip_master() -> list[dict]:
    """Seam for tests. Downloads Angel One's full instrument list (tens of MB)."""
    import requests

    resp = requests.get(SCRIP_MASTER_URL, timeout=60)
    resp.raise_for_status()
    return resp.json()


def _load_token_map() -> Optional[dict[str, str]]:
    """NSE equity symbol (e.g. 'RELIANCE') → instrument token, cached on disk for a day."""
    global _token_map, _map_failed_at
    with _map_lock:
        if _token_map is not None:
            return _token_map
        try:
            if time.time() - _TOKEN_CACHE_PATH.stat().st_mtime < _TOKEN_CACHE_TTL_SEC:
                _token_map = json.loads(_TOKEN_CACHE_PATH.read_text(encoding="utf-8"))
                return _token_map
        except (OSError, ValueError):
            pass  # no/old/corrupt cache → download
        if time.monotonic() - _map_failed_at < _MAP_FAILURE_COOLDOWN_SEC:
            return None
        try:
            rows = _download_scrip_master()
            mapping = {
                str(r["symbol"])[:-3].upper(): str(r["token"])
                for r in rows
                if r.get("exch_seg") == "NSE" and str(r.get("symbol", "")).endswith("-EQ")
            }
            if not mapping:
                raise ValueError("no NSE equity rows in scrip master")
        except Exception as exc:  # noqa: BLE001
            _map_failed_at = time.monotonic()
            log.warning("SmartAPI scrip master unavailable (%s): %s", type(exc).__name__, exc)
            return None
        _token_map = mapping
        try:
            _TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _TOKEN_CACHE_PATH.write_text(json.dumps(mapping), encoding="utf-8")
        except OSError as exc:
            log.warning("Could not cache SmartAPI tokens: %s", exc)
        return _token_map


# ── Candles ───────────────────────────────────────────────────────────────────

def _parse_candles(data: list) -> list[dict[str, Any]]:
    """[[iso_ts, o, h, l, c, v], ...] → market_data row shape (date is a datetime.date)."""
    rows: list[dict[str, Any]] = []
    for candle in data:
        try:
            ts, o, h, low, c, v = candle[:6]
            rows.append({
                "date": datetime.fromisoformat(str(ts)).date(),
                "open": float(o),
                "high": float(h),
                "low": float(low),
                "close": float(c),
                "volume": int(float(v)),
            })
        except (ValueError, TypeError, IndexError):
            continue
    rows.sort(key=lambda r: r["date"])
    return rows


def fetch_daily_candles(
    ticker: str, start: date, end: date
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    Daily OHLCV for an NSE equity. `ticker` may be 'RELIANCE' or 'RELIANCE.NS'.

    Returns (rows, None) on success or ([], reason) on any failure; the caller
    is expected to fall back to another source. Prices are NOT adjusted for
    splits/bonuses (yfinance's are).
    """
    if not is_configured():
        return [], "SmartAPI not configured"

    symbol = ticker.strip().upper()
    if symbol.endswith(".BO"):
        return [], "SmartAPI: BSE tickers are not supported"
    if symbol.endswith(".NS"):
        symbol = symbol[:-3]

    tokens = _load_token_map()
    if tokens is None:
        return [], "SmartAPI: instrument list unavailable"
    token = tokens.get(symbol)
    if token is None:
        return [], f"SmartAPI: no NSE equity token for {symbol}"

    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": "ONE_DAY",
        "fromdate": f"{start:%Y-%m-%d} 09:00",
        "todate": f"{end:%Y-%m-%d} 15:30",
    }

    err = "unknown error"
    for attempt in (0, 1):  # second attempt re-logs-in (sessions expire)
        client = _get_session()
        if client is None:
            return [], "SmartAPI: login unavailable"
        try:
            resp = client.getCandleData(params)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        else:
            if resp and resp.get("status"):
                rows = _parse_candles(resp.get("data") or [])
                if rows:
                    return rows, None
                return [], f"SmartAPI returned no candles for {symbol}"
            err = str((resp or {}).get("message", "request rejected"))
        _drop_session()
    return [], f"SmartAPI candle request failed: {err}"
