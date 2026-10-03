"""
app/llm.py
----------
OpenAI-compatible LLM client — provider-agnostic.

Reads all connection details from environment variables so no provider URL
or key is hardcoded.  Works with any OpenAI-compatible endpoint, including:
  - OpenRouter  (https://openrouter.ai/api/v1)
  - NVIDIA NIM  (https://integrate.api.nvidia.com/v1)
  - Any other OpenAI-compatible proxy

Environment variables
---------------------
LLM_BASE_URL          Base URL for the OpenAI-compatible API.
                      Default: https://openrouter.ai/api/v1
LLM_API_KEY           API key for the provider.
                      Falls back to OPENROUTER_API_KEY for backwards compat.
LLM_MODEL_FAST        Model name for lightweight tasks.
                      Falls back to OPENROUTER_MODEL_FAST.
LLM_MODEL_REASONING   Model name for structured-argument agents.
                      Falls back to OPENROUTER_MODEL_REASONING.

Usage:
    from app.llm import fast_client, reasoning_client, FAST_MODEL, REASONING_MODEL

Design notes:
- Model names and the base URL are read from .env so they can be swapped
  without touching code.
- `call_structured` wraps a single chat completion with:
    * automatic JSON parsing
    * up to MAX_RETRIES retries on Pydantic validation failure
    * returns (parsed_model, error_string) — never raises
- The clients are module-level singletons; they are None if the API key is
  not set (allows the data layer to run without LLM calls).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional, Type, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

log = logging.getLogger(__name__)

MAX_RETRIES = 2  # retries on Pydantic validation failure

# ── Provider configuration — all from environment, nothing hardcoded ──────────

# Base URL: LLM_BASE_URL takes priority; fall back to the OpenRouter default
# so existing .env files that only set OPENROUTER_API_KEY keep working.
# An empty string is treated as "not set" so the default kicks in.
LLM_BASE_URL: str = (
    os.getenv("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
)

# API key: LLM_API_KEY takes priority; fall back to OPENROUTER_API_KEY.
_api_key: str = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")

# Model names: LLM_MODEL_* takes priority; fall back to OPENROUTER_MODEL_*.
FAST_MODEL: str = (
    os.getenv("LLM_MODEL_FAST")
    or os.getenv("OPENROUTER_MODEL_FAST", "mistralai/mistral-7b-instruct:free")
)
REASONING_MODEL: str = (
    os.getenv("LLM_MODEL_REASONING")
    or os.getenv("OPENROUTER_MODEL_REASONING", "mistralai/mistral-7b-instruct:free")
)

# ── Client singletons — None when no API key is configured ────────────────────

fast_client: Optional[OpenAI] = None
reasoning_client: Optional[OpenAI] = None

if _api_key:
    _base_kwargs: dict = {
        "api_key": _api_key,
        "base_url": LLM_BASE_URL,
    }
    # OpenRouter requires these extra headers; they are harmless on other
    # providers so we always send them.
    _base_kwargs["default_headers"] = {
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "InvestDebate",
    }
    fast_client = OpenAI(**_base_kwargs)
    reasoning_client = OpenAI(**_base_kwargs)
else:
    log.warning(
        "No LLM API key found (LLM_API_KEY / OPENROUTER_API_KEY not set) — "
        "LLM calls will be skipped. Data layer tools still work without it."
    )

T = TypeVar("T", bound=BaseModel)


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
    Returns (None, error_message) after MAX_RETRIES failures.

    The LLM is instructed to return only valid JSON matching the schema.
    On Pydantic validation failure, the schema and the error are fed back
    to the model for one more attempt (up to MAX_RETRIES).
    """
    schema_str = json.dumps(response_model.model_json_schema(), indent=2)
    last_error: str = "unknown error"

    for attempt in range(MAX_RETRIES + 1):
        try:
            if attempt == 0:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"{user_prompt}\n\n"
                            f"Respond with ONLY valid JSON matching this schema:\n{schema_str}"
                        ),
                    },
                ]
            else:
                # Feed the validation error back so the model can self-correct
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"{user_prompt}\n\n"
                            f"Respond with ONLY valid JSON matching this schema:\n{schema_str}\n\n"
                            f"Your previous attempt failed with this error:\n{last_error}\n"
                            "Fix the JSON and try again."
                        ),
                    },
                ]

            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content.strip()
            data = json.loads(raw)
            return response_model.model_validate(data), None

        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            log.warning(
                "call_structured attempt %d/%d failed for %s: %s",
                attempt + 1,
                MAX_RETRIES + 1,
                response_model.__name__,
                last_error,
            )
        except Exception as exc:
            # Non-retryable errors (network, auth, rate-limit)
            return None, f"LLM call failed: {exc}"

    return None, f"Max retries exceeded for {response_model.__name__}: {last_error}"
