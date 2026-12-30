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
FALLBACK_MODEL        Fallback model name if all retries fail.
LLM_RPM               Max requests per minute across all callers (default: 40).
LLM_CONCURRENCY       Max concurrent in-flight calls (default: 4).
LLM_CACHE_TTL_SEC     Cache TTL in seconds (default: 3600 = 1 h).  Set 0 to disable.
LLM_TIMEOUT_SEC       Per-call HTTP timeout in seconds (default: 40).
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
import re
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
LLM_TIMEOUT_SEC     = int(os.getenv("LLM_TIMEOUT_SEC", "40"))  # per-call HTTP timeout


class MalformedResponseError(Exception):
    """Raised when LLM response structure is invalid (missing choices, content, etc.)."""
    pass


class LLMEmptyResponseError(Exception):
    """Raised when LLM response is None, has no choices, or has empty content."""
    pass

# ── Provider configuration ─────────────────────────────────────────────────────

LLM_BASE_URL: str = os.getenv("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
_api_key: str     = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")

FAST_MODEL: str = (
    os.getenv("LLM_MODEL_FAST")
    or os.getenv("OPENROUTER_MODEL_FAST", "google/gemma-4-31b-it:free")
)
REASONING_MODEL: str = (
    os.getenv("LLM_MODEL_REASONING")
    or os.getenv("OPENROUTER_MODEL_REASONING", "google/gemma-4-31b-it:free")
)
FALLBACK_MODEL: str = os.getenv("FALLBACK_MODEL", "")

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


def _unsupported_json_mode(exc: Exception) -> bool:
    """True when the provider rejected response_format/structured outputs."""
    msg = str(exc).lower()
    return (
        "structured-output" in msg
        or "response_format" in msg
        or "does not support feature" in msg
    )


def _extract_json(raw: str) -> str:
    """Strip markdown code fences some models wrap around their JSON."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_+-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _is_retryable_error(msg: str) -> bool:
    """Transient errors worth retrying: 503, 429, timeout, connection drops."""
    low = msg.lower()
    return (
        "429" in msg
        or "rate limit" in low
        or "503" in msg
        or "timeout" in low
        or "timed out" in low
        or "connection" in low
    )


# ── Core call with rate limiting + 429 backoff ─────────────────────────────────

def _call_once(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float,
    json_format: bool = True,
    json_schema: Optional[dict] = None,
    max_tokens: int = 2048,
) -> str:
    """
    Make a single chat-completion call, respecting the token bucket and
    concurrency cap.  Retries up to MAX_BACKOFF_RETRIES times on HTTP 429.
    Returns the raw content string.  Raises on all other errors.

    When available, `json_schema` constrains the response to the Pydantic
    model's schema. Providers that reject JSON Schema fall back to JSON mode.
    json_format=False omits response_format for fallback models that do not
    support structured outputs.
    """
    for backoff_attempt in range(MAX_BACKOFF_RETRIES + 1):
        _rate_limiter.acquire()
        with _concurrency:
            try:
                kwargs: dict = dict(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if json_format:
                    if json_schema is None:
                        kwargs["response_format"] = {"type": "json_object"}
                    else:
                        kwargs["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_response",
                                "schema": json_schema,
                            },
                        }
                try:
                    resp = client.chat.completions.create(**kwargs)
                except Exception as exc:
                    if json_schema is None or not _unsupported_json_mode(exc):
                        raise
                    log.warning(
                        "Provider does not support JSON Schema response format; "
                        "retrying %s with JSON mode",
                        model,
                    )
                    kwargs["response_format"] = {"type": "json_object"}
                    resp = client.chat.completions.create(**kwargs)
                # Guard against malformed/empty responses
                if not resp or not getattr(resp, "choices", None):
                    raise LLMEmptyResponseError("LLM response missing 'choices'")
                if not resp.choices:
                    raise LLMEmptyResponseError("LLM response has empty 'choices'")
                choice = resp.choices[0]
                if not getattr(choice, "message", None):
                    raise LLMEmptyResponseError("LLM response choice missing 'message'")
                content = choice.message.content
                if content is None:
                    raise LLMEmptyResponseError("LLM response message content is None")
                content = content.strip()
                if not content:
                    raise LLMEmptyResponseError("LLM response message content is empty")
                return content
            except Exception as exc:
                msg = str(exc)
                if _is_retryable_error(msg) and backoff_attempt < MAX_BACKOFF_RETRIES:
                    sleep_sec = min(BACKOFF_CAP_SEC, BACKOFF_BASE_SEC * (2 ** backoff_attempt))
                    if "429" in msg or "rate limit" in msg.lower():
                        reason = "rate-limited"
                    elif "503" in msg:
                        reason = "503"
                    elif "connection" in msg.lower():
                        reason = "connection error"
                    else:
                        reason = "timeout"
                    log.warning(
                        "LLM %s (attempt %d/%d); sleeping %ss",
                        reason, backoff_attempt + 1, MAX_BACKOFF_RETRIES, sleep_sec,
                    )
                    time.sleep(sleep_sec)
                    continue
                # Re-raise LLMEmptyResponseError as-is for the outer retry loop
                if isinstance(exc, LLMEmptyResponseError):
                    raise
                log.warning("LLM call failed (shape: %s): %s", type(resp).__name__ if 'resp' in locals() else "no_response", exc)
                raise  # non-retryable, or exhausted backoff retries

    raise LLMEmptyResponseError("LLM call failed after backoff retries")


# ── Public: structured call with Pydantic validation ──────────────────────────

def call_structured(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float = 0.2,
    step_name: str = "",
) -> tuple[Optional[T], Optional[str]]:
    """
    Call the LLM and parse the response into `response_model`.

    Returns (parsed_instance, None) on success.
    Returns (None, error_message) on failure after retries.

    - Successful validated outputs are cached (TTL = LLM_CACHE_TTL_SEC).
    - Errors are never cached.
    - Rate limiter and 429/503/timeout backoff are applied inside _call_once.
    - Retries on LLMEmptyResponseError, 503, 429, timeout up to 2 times with backoff (2s, 5s).
    - Falls back to FALLBACK_MODEL env var if all retries fail.
    """
    step = step_name or response_model.__name__
    response_schema = response_model.model_json_schema()
    schema_str = json.dumps(response_schema, indent=2)
    last_error: str = "unknown error"
    attempt = 0

    # First, try the primary model with retries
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
            prompt_text = "\n".join(message["content"] for message in messages)
            print(
                f"[profile] LLM prompt size: step={step} model={model} "
                f"attempt={attempt + 1} chars={len(prompt_text)} "
                f"words_approx={len(prompt_text.split())}"
            )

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

            t0 = time.perf_counter()
            raw  = _call_once(
                client, model, messages, temperature, json_schema=response_schema
            )
            data = json.loads(_extract_json(raw), strict=False)
            result = response_model.model_validate(data)
            elapsed = time.perf_counter() - t0
            print(f"[timing] {step}: {elapsed:.1f}s")

            # Cache the validated result
            if ck is not None:
                _cache_set(ck, json.dumps(data))

            return result, None

        except (json.JSONDecodeError, ValidationError, MalformedResponseError) as exc:
            last_error = str(exc)
            log.warning(
                "call_structured attempt %d/%d validation failed for %s: %s",
                attempt + 1, MAX_RETRIES + 1, response_model.__name__, last_error,
            )
        except LLMEmptyResponseError as exc:
            elapsed = time.perf_counter() - t0 if 't0' in locals() else 0
            last_error = str(exc)
            log.warning(
                "call_structured attempt %d/%d empty response for %s: %s",
                attempt + 1, MAX_RETRIES + 1, response_model.__name__, last_error,
            )
            print(f"[timing] {step} empty response (attempt {attempt+1}/{MAX_RETRIES+1}): {elapsed:.1f}s")
        except Exception as exc:
            elapsed = time.perf_counter() - t0 if 't0' in locals() else 0
            msg = str(exc)
            if _is_retryable_error(msg):
                last_error = msg
                if attempt < MAX_RETRIES:
                    log.warning(
                        "call_structured attempt %d/%d retryable error for %s: %s",
                        attempt + 1, MAX_RETRIES + 1, response_model.__name__, last_error,
                    )
                    print(f"[timing] {step} retryable error (attempt {attempt+1}/{MAX_RETRIES+1}): {elapsed:.1f}s")
                    # Wait before retry: 2s, then 5s
                    sleep_sec = 2 if attempt == 0 else 5
                    time.sleep(sleep_sec)
                    continue
                # Retries exhausted on a retryable error → fall through to the
                # FALLBACK_MODEL block below instead of returning early.
                print(f"[timing] {step} retryable error, retries exhausted (attempt {attempt+1}/{MAX_RETRIES+1}): {elapsed:.1f}s")
                break
            print(f"[timing] {step} failed (attempt {attempt+1}/{MAX_RETRIES+1}): {elapsed:.1f}s")
            return None, f"LLM call failed: {exc}"

    # All primary model retries exhausted — try fallback model if configured
    if FALLBACK_MODEL and FALLBACK_MODEL != model:
        log.warning(
            "All retries exhausted for %s, trying fallback model: %s",
            model, FALLBACK_MODEL
        )
        try:
            t0 = time.perf_counter()
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": (
                    f"{user_prompt}\n\n"
                    f"Respond with ONLY valid JSON matching this schema:\n{schema_str}"
                )},
            ]
            prompt_text = "\n".join(message["content"] for message in messages)
            print(
                f"[profile] LLM prompt size: step={step} model={FALLBACK_MODEL} "
                f"attempt=fallback chars={len(prompt_text)} "
                f"words_approx={len(prompt_text.split())}"
            )

            def _fallback_once() -> str:
                """One fallback attempt: JSON mode → no JSON mode → one empty-retry."""
                try:
                    return _call_once(
                        client,
                        FALLBACK_MODEL,
                        messages,
                        temperature,
                        json_schema=response_schema,
                    )
                except Exception as exc:
                    if not _unsupported_json_mode(exc):
                        raise
                # Fallback model rejects response_format — retry without it;
                # the prompt still demands strict JSON.
                log.warning(
                    "Fallback model %s does not support response_format; retrying without JSON mode",
                    FALLBACK_MODEL,
                )
                try:
                    return _call_once(
                        client, FALLBACK_MODEL, messages, temperature, json_format=False
                    )
                except LLMEmptyResponseError:
                    # Free-tier models intermittently return content=None — one more try.
                    return _call_once(
                        client, FALLBACK_MODEL, messages, temperature, json_format=False
                    )

            try:
                raw    = _fallback_once()
                data   = json.loads(_extract_json(raw), strict=False)
                result = response_model.model_validate(data)
            except (json.JSONDecodeError, ValidationError, LLMEmptyResponseError):
                # Truncated / garbled output from a free model — one more full try.
                log.warning(
                    "Fallback model %s returned unparseable output; retrying", FALLBACK_MODEL
                )
                raw    = _fallback_once()
                data   = json.loads(_extract_json(raw), strict=False)
                result = response_model.model_validate(data)

            elapsed = time.perf_counter() - t0
            print(f"[timing] {step} (fallback {FALLBACK_MODEL}): {elapsed:.1f}s")
            return result, None
        except Exception as exc:
            elapsed = time.perf_counter() - t0 if 't0' in locals() else 0
            print(f"[timing] {step} fallback failed: {elapsed:.1f}s")
            log.warning("Fallback model %s failed: %s", FALLBACK_MODEL, exc)
            return None, f"Max retries exceeded for {response_model.__name__}: {last_error}; fallback also failed: {exc}"

    elapsed = time.perf_counter() - t0 if 't0' in locals() else 0
    print(f"[timing] {step} max retries exceeded: {elapsed:.1f}s")
    return None, f"Max retries exceeded for {response_model.__name__}: {last_error}"
