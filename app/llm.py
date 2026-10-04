"""
app/llm.py
----------
OpenAI-compatible LLM client — provider-agnostic, rate-limited, cached.

Environment variables
---------------------
LLM_BASE_URL          Base URL for the OpenAI-compatible API.
                      Default: https://openrouter.ai/api/v1
LLM_API_KEY           API key.  Falls back to OPENROUTER_API_KEY.
LLM_MODEL_FAST        Fast/lightweight model.  Falls back to OPENROUTER_MODEL_FAST.
LLM_MODEL_REASONING   Structured-argument model.  Falls back to OPENROUTER_MODEL_REASONING.
LLM_RPM               Max requests per minute across all callers (default: 40).
LLM_CONCURRENCY       Max concurrent in-flight calls (default: 4).
LLM_CACHE_TTL_SEC     Cache TTL in seconds (default: 3600 = 1 h).  Set 0 to disable.
LLM_TIMEOUT_SEC       Per-call HTTP timeout in seconds (default: 45).
                      Increase for slow providers; decrease to fail fast on free tiers.

Rate limiter
------------
Token-bucket at LLM_RPM.  On HTTP 429 the call backs off for BACKOFF_BASE_SEC * 2**attempt
seconds (capped at BACKOFF_CAP_SEC) then retries.  The Pydantic retry loop sits on top of
the rate-limited call, so the total call budget is (1 + MAX_RETRIES) * (1 + MAX_BACKOFF_RETRIES).

Disk cache
----------
Successful, schema-validated outputs are cached in data/.llm_cache.db (SQLite, stdlib only —
no diskcache dependency; compatible with Python 3.14).
Cache key = SHA-256(model + system_prompt + user_prompt + str(temperature)).
Errors are NEVER cached.  Cache TTL is configurable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
import threading
from pathlib import Path
from typing import Optional, Type, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

log = logging.getLogger(__name__)

MAX_RETRIES = 2          # Pydantic-validation retries per call
MAX_BACKOFF_RETRIES = 3  # 429 backoff retries per attempt
BACKOFF_BASE_SEC    = 2  # seconds before first backoff
BACKOFF_CAP_SEC     = 20 # maximum backoff sleep (reduced: free tier hangs → fail fast)
LLM_TIMEOUT_SEC     = int(os.getenv("LLM_TIMEOUT_SEC", "45"))  # per-call HTTP timeout

# ── Provider configuration ─────────────────────────────────────────────────────

LLM_BASE_URL: str = os.getenv("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
_api_key: str     = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")

FAST_MODEL: str = (
    os.getenv("LLM_MODEL_FAST")
    or os.getenv("OPENROUTER_MODEL_FAST", "mistralai/mistral-7b-instruct:free")
)
REASONING_MODEL: str = (
    os.getenv("LLM_MODEL_REASONING")
    or os.getenv("OPENROUTER_MODEL_REASONING", "mistralai/mistral-7b-instruct:free")
)

# ── Rate limiter — token bucket ────────────────────────────────────────────────

_RPM         = max(1, int(os.getenv("LLM_RPM", "40")))
_CONCURRENCY = max(1, int(os.getenv("LLM_CONCURRENCY", "4")))

class _TokenBucket:
    """
    Thread-safe token bucket.  Replenishes at `rate` tokens/second (= RPM/60).
    `acquire()` blocks until a token is available.
    """

    def __init__(self, rate_per_min: int) -> None:
        self._rate    = rate_per_min / 60.0   # tokens per second
        self._tokens  = float(rate_per_min)   # start full
        self._last    = time.monotonic()
        self._lock    = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(
                    float(_RPM),               # cap at bucket size
                    self._tokens + elapsed * self._rate,
                )
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
            time.sleep(0.05)  # yield briefly before retrying


_rate_limiter  = _TokenBucket(_RPM)
_concurrency   = threading.Semaphore(_CONCURRENCY)

# ── SQLite disk cache ──────────────────────────────────────────────────────────

_CACHE_TTL  = int(os.getenv("LLM_CACHE_TTL_SEC", "3600"))
_DATA_DIR   = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent / "data"))
_CACHE_PATH = _DATA_DIR / ".llm_cache.db"

_cache_lock = threading.Lock()
_cache_conn: Optional[sqlite3.Connection] = None


def _get_cache_conn() -> Optional[sqlite3.Connection]:
    """Return the shared cache connection, creating the table if needed."""
    global _cache_conn
    if _CACHE_TTL <= 0:
        return None
    with _cache_lock:
        if _cache_conn is None:
            try:
                _DATA_DIR.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(_CACHE_PATH), check_same_thread=False)
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS llm_cache "
                    "(key TEXT PRIMARY KEY, value TEXT, expires_at REAL)"
                )
                conn.commit()
                _cache_conn = conn
            except Exception as exc:
                log.warning("LLM cache unavailable: %s", exc)
                return None
        return _cache_conn


def _cache_key(model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
    raw = f"{model}\x00{system_prompt}\x00{user_prompt}\x00{temperature}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> Optional[str]:
    conn = _get_cache_conn()
    if conn is None:
        return None
    try:
        with _cache_lock:
            row = conn.execute(
                "SELECT value FROM llm_cache WHERE key=? AND expires_at > ?",
                (key, time.time()),
            ).fetchone()
        return row[0] if row else None
    except Exception:
        return None


def _cache_set(key: str, value: str) -> None:
    conn = _get_cache_conn()
    if conn is None:
        return
    try:
        expires = time.time() + _CACHE_TTL
        with _cache_lock:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, value, expires_at) VALUES (?,?,?)",
                (key, value, expires),
            )
            conn.commit()
    except Exception as exc:
        log.debug("LLM cache write failed: %s", exc)

# ── Client singletons ──────────────────────────────────────────────────────────

fast_client: Optional[OpenAI] = None
reasoning_client: Optional[OpenAI] = None

if _api_key:
    _base_kwargs: dict = {
        "api_key":  _api_key,
        "base_url": LLM_BASE_URL,
        "timeout":  LLM_TIMEOUT_SEC,
        "default_headers": {
            "HTTP-Referer": "http://localhost:8000",
            "X-Title":      "InvestDebate",
        },
    }
    fast_client      = OpenAI(**_base_kwargs)
    reasoning_client = OpenAI(**_base_kwargs)
else:
    log.warning(
        "No LLM API key found (LLM_API_KEY / OPENROUTER_API_KEY not set) — "
        "LLM calls will be skipped. Data layer tools still work without it."
    )

T = TypeVar("T", bound=BaseModel)


# ── Core call with rate limiting + 429 backoff ─────────────────────────────────

def _call_once(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float,
) -> str:
    """
    Make a single chat-completion call, respecting the token bucket and
    concurrency cap.  Retries up to MAX_BACKOFF_RETRIES times on HTTP 429.
    Returns the raw content string.  Raises on all other errors.
    """
    for backoff_attempt in range(MAX_BACKOFF_RETRIES + 1):
        _rate_limiter.acquire()
        with _concurrency:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=2048,
                    response_format={"type": "json_object"},
                )
                return resp.choices[0].message.content.strip()
            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "rate limit" in msg.lower()
                if is_rate_limit and backoff_attempt < MAX_BACKOFF_RETRIES:
                    sleep_sec = min(BACKOFF_CAP_SEC, BACKOFF_BASE_SEC * (2 ** backoff_attempt))
                    log.warning(
                        "LLM 429 rate-limited (attempt %d/%d); sleeping %ss",
                        backoff_attempt + 1, MAX_BACKOFF_RETRIES, sleep_sec,
                    )
                    time.sleep(sleep_sec)
                    continue
                raise  # non-429, or exhausted backoff retries


# ── Public: structured call with Pydantic validation ──────────────────────────

def call_structured(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float = 0.2,
) -> tuple[Optional[T], Optional[str]]:
    """
    Call the LLM and parse the response into `response_model`.

    Returns (parsed_instance, None) on success.
    Returns (None, error_message) on failure after retries.

    - Successful validated outputs are cached (TTL = LLM_CACHE_TTL_SEC).
    - Errors are never cached.
    - Rate limiter and 429 backoff are applied inside _call_once.
    """
    schema_str = json.dumps(response_model.model_json_schema(), indent=2)
    last_error: str = "unknown error"

    for attempt in range(MAX_RETRIES + 1):
        try:
            if attempt == 0:
                full_user = (
                    f"{user_prompt}\n\n"
                    f"Respond with ONLY valid JSON matching this schema:\n{schema_str}"
                )
            else:
                full_user = (
                    f"{user_prompt}\n\n"
                    f"Respond with ONLY valid JSON matching this schema:\n{schema_str}\n\n"
                    f"Your previous attempt failed with this error:\n{last_error}\n"
                    "Fix the JSON and try again."
                )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": full_user},
            ]

            # Check cache (only on first attempt; retries skip cache to get fresh output)
            if attempt == 0:
                ck = _cache_key(model, system_prompt, full_user, temperature)
                cached = _cache_get(ck)
                if cached is not None:
                    try:
                        data = json.loads(cached)
                        result = response_model.model_validate(data)
                        log.debug("LLM cache hit for %s", response_model.__name__)
                        return result, None
                    except Exception:
                        pass  # stale/corrupt cache entry — fall through to live call
            else:
                ck = None

            raw  = _call_once(client, model, messages, temperature)
            data = json.loads(raw)
            result = response_model.model_validate(data)

            # Cache the validated result
            if ck is not None:
                _cache_set(ck, json.dumps(data))

            return result, None

        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            log.warning(
                "call_structured attempt %d/%d validation failed for %s: %s",
                attempt + 1, MAX_RETRIES + 1, response_model.__name__, last_error,
            )
        except Exception as exc:
            return None, f"LLM call failed: {exc}"

    return None, f"Max retries exceeded for {response_model.__name__}: {last_error}"
