"""
tests/test_llm.py
-----------------
Unit tests for app/llm.py.

Verifies that:
  1. LLM_BASE_URL and LLM_API_KEY are read from the environment and forwarded
     to the OpenAI client (the primary goal of the configurable-provider work).
  2. Legacy OPENROUTER_* vars still work as fallbacks.
  3. LLM_API_KEY takes priority over OPENROUTER_API_KEY.
  4. LLM_MODEL_FAST / LLM_MODEL_REASONING take priority over OPENROUTER_MODEL_*.
  5. call_structured returns the parsed model on a valid first-attempt response.
  6. call_structured retries on Pydantic validation failure and returns the
     parsed model on the second attempt.
  7. call_structured returns (None, error) after MAX_RETRIES exhausted.
  8. call_structured returns (None, error) immediately on a non-retryable
     exception (network / auth).

All tests use importlib.reload so each test gets a fresh module state without
leaking environment variables across tests.
"""

from __future__ import annotations

import importlib
import json
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel


# ── helpers ───────────────────────────────────────────────────────────────────

class _Simple(BaseModel):
    value: int


class _Text(BaseModel):
    value: str


def _make_completion(content: str) -> MagicMock:
    """Build a minimal mock that looks like an openai ChatCompletion."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# All provider-related env vars — set them all explicitly in every test
# so that real values from the developer's .env never leak into the reload.
_ALL_PROVIDER_VARS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL_FAST",
    "LLM_MODEL_REASONING",
    "FALLBACK_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL_FAST",
    "OPENROUTER_MODEL_REASONING",
)


def _reload_llm(env: dict) -> object:
    """
    Reload app.llm under a fully controlled environment with a mocked OpenAI class.

    `env` only needs to specify the vars relevant to the test; every other
    provider var is blanked out so the developer's real .env cannot interfere.

    Returns (module, MockOpenAI_class).
    """
    import app.llm as llm_mod  # ensure it is importable before reload

    # Build a clean overlay: blank all provider vars first, then apply test values
    full_env = {k: "" for k in _ALL_PROVIDER_VARS}
    full_env.update(env)

    mock_openai_cls = MagicMock()
    # Each OpenAI(**kwargs) call returns a fresh mock; store kwargs for assertions
    mock_openai_cls.side_effect = lambda **kw: MagicMock(_init_kwargs=kw)

    with patch.dict("os.environ", full_env, clear=False), \
         patch("openai.OpenAI", mock_openai_cls):
        module = importlib.reload(llm_mod)

    return module, mock_openai_cls


# ── 1. LLM_BASE_URL and LLM_API_KEY forwarded to client ──────────────────────

class TestProviderConfig:
    def test_llm_base_url_and_key_used(self):
        """Client is constructed with LLM_BASE_URL and LLM_API_KEY."""
        env = {
            "LLM_BASE_URL": "https://integrate.api.nvidia.com/v1",
            "LLM_API_KEY": "nvapi-testkey",
            # clear legacy vars so they don't interfere
            "OPENROUTER_API_KEY": "",
        }
        mod, mock_cls = _reload_llm(env)

        assert mock_cls.called, "OpenAI() was never called — client not created"
        call_kwargs = mock_cls.call_args.kwargs
        assert call_kwargs["base_url"] == "https://integrate.api.nvidia.com/v1"
        assert call_kwargs["api_key"] == "nvapi-testkey"

    def test_openrouter_legacy_vars_still_work(self):
        """Existing OPENROUTER_* vars work when the new LLM_* vars are absent."""
        env = {
            "LLM_BASE_URL": "",
            "LLM_API_KEY": "",
            "OPENROUTER_API_KEY": "sk-or-v1-legacykey",
            "OPENROUTER_MODEL_FAST": "legacy/fast-model",
            "OPENROUTER_MODEL_REASONING": "legacy/reason-model",
        }
        mod, mock_cls = _reload_llm(env)

        assert mock_cls.called
        call_kwargs = mock_cls.call_args.kwargs
        # Falls back to OpenRouter default URL
        assert call_kwargs["base_url"] == "https://openrouter.ai/api/v1"
        assert call_kwargs["api_key"] == "sk-or-v1-legacykey"
        assert mod.FAST_MODEL == "legacy/fast-model"
        assert mod.REASONING_MODEL == "legacy/reason-model"

    def test_llm_api_key_takes_priority_over_openrouter(self):
        """LLM_API_KEY wins when both keys are present."""
        env = {
            "LLM_API_KEY": "new-priority-key",
            "OPENROUTER_API_KEY": "old-legacy-key",
            "LLM_BASE_URL": "",
        }
        mod, mock_cls = _reload_llm(env)

        assert mock_cls.called
        assert mock_cls.call_args.kwargs["api_key"] == "new-priority-key"

    def test_llm_model_vars_take_priority(self):
        """LLM_MODEL_* beats OPENROUTER_MODEL_* when both are set."""
        env = {
            "LLM_API_KEY": "any-key",
            "LLM_BASE_URL": "https://integrate.api.nvidia.com/v1",
            "LLM_MODEL_FAST": "nvidia/fast-override",
            "LLM_MODEL_REASONING": "nvidia/reason-override",
            "OPENROUTER_MODEL_FAST": "should/not-be-used",
            "OPENROUTER_MODEL_REASONING": "should/not-be-used",
        }
        mod, _ = _reload_llm(env)

        assert mod.FAST_MODEL == "nvidia/fast-override"
        assert mod.REASONING_MODEL == "nvidia/reason-override"

    def test_no_client_when_no_key(self):
        """Both clients stay None when no key is configured."""
        env = {
            "LLM_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "LLM_BASE_URL": "",
        }
        mod, mock_cls = _reload_llm(env)

        assert not mock_cls.called
        assert mod.fast_client is None
        assert mod.reasoning_client is None


# ── 2–4. call_structured behaviour ────────────────────────────────────────────

class TestCallStructured:
    """
    Tests run against the real call_structured function with a mock client.

    The disk cache is bypassed in every test by patching _cache_get to always
    return None (no hit) and _cache_set to a no-op.  This ensures call counts
    reflect live calls only, not cache hits from previous test runs.
    """

    def _client(self, *responses) -> MagicMock:
        """Return a mock OpenAI client whose create() yields the given responses."""
        client = MagicMock()
        client.chat.completions.create.side_effect = list(responses)
        return client

    def test_returns_parsed_model_on_success(self, capsys):
        from app.llm import call_structured

        client = self._client(_make_completion('{"value": 42}'))
        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert err is None
        assert result == _Simple(value=42)
        response_format = client.chat.completions.create.call_args.kwargs["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["schema"] == _Simple.model_json_schema()
        output = capsys.readouterr().out
        assert "[profile] LLM prompt size: step=_Simple model=any-model" in output
        assert "words_approx=" in output

    def test_retries_on_validation_failure_then_succeeds(self):
        """First response is invalid JSON for the schema; second is valid."""
        from app.llm import call_structured

        bad  = _make_completion('{"wrong_field": "oops"}')
        good = _make_completion('{"value": 7}')
        client = self._client(bad, good)

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert err is None
        assert result == _Simple(value=7)
        assert client.chat.completions.create.call_count == 2

    def test_returns_none_error_after_max_retries(self):
        """All attempts return invalid output → (None, error_str) after retries."""
        from app.llm import call_structured, MAX_RETRIES

        bad = _make_completion('{"wrong_field": "always bad"}')
        client = self._client(*[bad] * (MAX_RETRIES + 1))

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert result is None
        assert err is not None
        assert "Max retries exceeded" in err
        assert client.chat.completions.create.call_count == MAX_RETRIES + 1

    def test_non_retryable_exception_returns_immediately(self):
        """A network/auth error returns (None, error) without retrying."""
        from app.llm import call_structured

        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("auth error")

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert result is None
        assert "LLM call failed" in err
        # Must not retry on non-retryable errors
        assert client.chat.completions.create.call_count == 1

    def test_malformed_response_missing_choices_returns_error(self):
        """Response without 'choices' returns (None, error) after retries."""
        from app.llm import call_structured, MAX_RETRIES

        client = MagicMock()
        client.chat.completions.create.return_value = MagicMock(spec=[])

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert result is None
        assert err is not None
        assert "Max retries exceeded" in err
        assert client.chat.completions.create.call_count == MAX_RETRIES + 1

    def test_malformed_response_empty_choices_returns_error(self):
        """Response with empty 'choices' list returns (None, error) after retries."""
        from app.llm import call_structured, MAX_RETRIES

        client = MagicMock()
        resp = MagicMock()
        resp.choices = []
        client.chat.completions.create.return_value = resp

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert result is None
        assert err is not None
        assert "Max retries exceeded" in err
        assert client.chat.completions.create.call_count == MAX_RETRIES + 1

    def test_malformed_response_missing_message_returns_error(self):
        """Response with choice missing 'message' returns (None, error) after retries."""
        from app.llm import call_structured, MAX_RETRIES

        client = MagicMock()
        choice = MagicMock(spec=[])
        resp = MagicMock()
        resp.choices = [choice]
        client.chat.completions.create.return_value = resp

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert result is None
        assert err is not None
        assert "Max retries exceeded" in err
        assert client.chat.completions.create.call_count == MAX_RETRIES + 1

    def test_malformed_response_none_content_returns_error(self):
        """Response with choice.message.content = None returns (None, error) after retries."""
        from app.llm import call_structured, MAX_RETRIES

        client = MagicMock()
        msg = MagicMock()
        msg.content = None
        choice = MagicMock()
        choice.message = msg
        resp = MagicMock()
        resp.choices = [choice]
        client.chat.completions.create.return_value = resp

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )
        assert result is None
        assert err is not None
        assert "Max retries exceeded" in err
        assert client.chat.completions.create.call_count == MAX_RETRIES + 1


# ── 9. FALLBACK_MODEL behaviour ───────────────────────────────────────────────

class TestFallbackModel:
    """
    When FALLBACK_MODEL is configured, call_structured must switch to it after
    the primary model exhausts retries on a retryable error (503/429/timeout)
    or an LLMEmptyResponseError — using the SAME client (same base URL/key).

    Note: _call_once has its own inner backoff loop (up to
    1 + MAX_BACKOFF_RETRIES HTTP calls per call_structured attempt), so these
    tests use a function side_effect keyed on the model name instead of a
    fixed-length response list.
    """

    _FALLBACK_ENV = {
        "LLM_API_KEY": "test-key",
        "LLM_BASE_URL": "https://openrouter.ai/api/v1",
        "FALLBACK_MODEL": "inclusionai/ling-3.1-flash",
    }

    @staticmethod
    def _recording_client(primary_behaviour, fallback_response):
        """
        Mock client that records every model id passed to create().
        primary_behaviour: callable(kwargs) -> response OR raises
        fallback_response: response returned for the fallback model.
        """
        seen_models: list[str] = []
        client = MagicMock()

        def _create(**kwargs):
            model = kwargs.get("model", "")
            seen_models.append(model)
            if model == "inclusionai/ling-3.1-flash":
                return fallback_response
            return primary_behaviour(kwargs)

        client.chat.completions.create.side_effect = _create
        client.seen_models = seen_models
        return client

    def test_fallback_used_after_503_retries_exhausted(self):
        """Primary raises 503 on every attempt → fallback model is called."""
        mod, _ = _reload_llm(self._FALLBACK_ENV)
        call_structured = mod.call_structured
        MAX_RETRIES = mod.MAX_RETRIES

        client = self._recording_client(
            primary_behaviour=lambda kw: (_ for _ in ()).throw(
                RuntimeError("503 Service Unavailable")
            ),
            fallback_response=_make_completion('{"value": 99}'),
        )

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"), \
             patch("time.sleep"):  # skip the 2s/5s retry backoff
            result, err = call_structured(
                client, "primary/model", "sys", "usr", _Simple,
                step_name="FallbackTest",
            )

        assert err is None, err
        assert result == _Simple(value=99)
        # The fallback model must have been called exactly once, last
        assert client.seen_models[-1] == "inclusionai/ling-3.1-flash"
        assert client.seen_models.count("inclusionai/ling-3.1-flash") == 1
        # Primary was tried on every call_structured attempt
        assert client.seen_models.count("primary/model") >= MAX_RETRIES + 1

    def test_fallback_used_after_empty_response(self):
        """Primary always returns empty content → fallback model is called."""
        mod, _ = _reload_llm(self._FALLBACK_ENV)
        call_structured = mod.call_structured
        MAX_RETRIES = mod.MAX_RETRIES

        client = self._recording_client(
            primary_behaviour=lambda kw: _make_completion("   "),  # whitespace-only
            fallback_response=_make_completion('{"value": 7}'),
        )

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"), \
             patch("time.sleep"):
            result, err = call_structured(
                client, "primary/model", "sys", "usr", _Simple,
                step_name="FallbackEmptyTest",
            )

        assert err is None, err
        assert result == _Simple(value=7)
        assert client.seen_models[-1] == "inclusionai/ling-3.1-flash"
        # Empty response is re-raised immediately (no inner backoff):
        # exactly one primary call per attempt, then the fallback.
        assert client.seen_models.count("primary/model") == MAX_RETRIES + 1

    def test_no_fallback_when_env_not_set(self):
        """Without FALLBACK_MODEL, exhausted retries return (None, error)."""
        mod, _ = _reload_llm({"LLM_API_KEY": "test-key", "FALLBACK_MODEL": ""})
        call_structured = mod.call_structured

        seen: list[str] = []
        client = MagicMock()

        def _create(**kwargs):
            seen.append(kwargs.get("model", ""))
            raise RuntimeError("503 Service Unavailable")

        client.chat.completions.create.side_effect = _create

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"), \
             patch("time.sleep"):
            result, err = call_structured(
                client, "primary/model", "sys", "usr", _Simple
            )

        assert result is None
        assert err is not None
        # No fallback model call happened
        assert "inclusionai/ling-3.1-flash" not in seen
        assert set(seen) == {"primary/model"}

    def test_non_retryable_error_does_not_trigger_fallback(self):
        """A non-retryable error (auth) returns immediately — no fallback call."""
        mod, _ = _reload_llm(self._FALLBACK_ENV)
        call_structured = mod.call_structured

        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("auth error")

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(
                client, "primary/model", "sys", "usr", _Simple
            )

        assert result is None
        assert "LLM call failed" in err
        assert client.chat.completions.create.call_count == 1

    def test_fallback_model_read_from_env(self):
        """FALLBACK_MODEL is read from the environment at import/reload time."""
        mod, _ = _reload_llm(self._FALLBACK_ENV)
        assert mod.FALLBACK_MODEL == "inclusionai/ling-3.1-flash"


# ── 10. Transient errors + lenient JSON parsing ───────────────────────────────

class TestTransientErrorsAndParsing:
    """
    Covers the three bugs found in the first live run:
      - connection errors must be retried, not fail the agent on attempt 1
      - literal control characters (newlines) inside JSON strings must parse
      - markdown code fences around JSON must be stripped before parsing
    """

    def test_connection_error_retried_then_succeeds(self):
        """A connection error is transient → retried, then succeeds."""
        mod, _ = _reload_llm({"LLM_API_KEY": "k", "FALLBACK_MODEL": ""})
        call_structured = mod.call_structured

        client = MagicMock()
        client.chat.completions.create.side_effect = [
            RuntimeError("Connection error."),
            _make_completion('{"value": 5}'),
        ]

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"), \
             patch("time.sleep"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple, step_name="ConnRetry"
            )

        assert err is None, err
        assert result == _Simple(value=5)
        assert client.chat.completions.create.call_count == 2

    def test_connection_error_always_fails_returns_error(self):
        """Persistent connection errors exhaust retries and return an error."""
        mod, _ = _reload_llm({"LLM_API_KEY": "k", "FALLBACK_MODEL": ""})
        call_structured = mod.call_structured
        MAX_RETRIES = mod.MAX_RETRIES

        seen: list[str] = []
        client = MagicMock()

        def _create(**kwargs):
            seen.append(kwargs.get("model", ""))
            raise RuntimeError("Connection error.")

        client.chat.completions.create.side_effect = _create

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"), \
             patch("time.sleep"):
            result, err = call_structured(
                client, "any-model", "sys", "usr", _Simple
            )

        assert result is None
        assert err is not None
        # Retried across all outer attempts, no fallback model ever called
        assert client.chat.completions.create.call_count > MAX_RETRIES
        assert set(seen) == {"any-model"}

    def test_connection_error_on_final_attempt_reaches_fallback(self):
        """Connection errors, like 503, must fall through to FALLBACK_MODEL."""
        mod, _ = _reload_llm({
            "LLM_API_KEY": "k",
            "FALLBACK_MODEL": "inclusionai/ling-3.1-flash",
        })
        call_structured = mod.call_structured

        client = MagicMock()

        def _create(**kwargs):
            if kwargs.get("model") == "inclusionai/ling-3.1-flash":
                return _make_completion('{"value": 3}')
            raise RuntimeError("Connection error.")

        client.chat.completions.create.side_effect = _create

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"), \
             patch("time.sleep"):
            result, err = call_structured(
                client, "primary/model", "sys", "usr", _Simple, step_name="ConnFallback"
            )

        assert err is None, err
        assert result == _Simple(value=3)
        models = [
            c.kwargs["model"]
            for c in client.chat.completions.create.call_args_list
        ]
        assert models[-1] == "inclusionai/ling-3.1-flash"

    def test_json_with_literal_newline_parses(self):
        """Literal control characters inside JSON strings are accepted."""
        mod, _ = _reload_llm({"LLM_API_KEY": "k", "FALLBACK_MODEL": ""})
        call_structured = mod.call_structured

        raw = '{"value": "line1' + chr(10) + 'line2"}'
        client = MagicMock()
        client.chat.completions.create.return_value = _make_completion(raw)

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(client, "m", "sys", "usr", _Text)

        assert err is None, err
        assert result == _Text(value="line1\nline2")

    def test_markdown_fenced_json_parses(self):
        """JSON wrapped in ```json fences is unwrapped before parsing."""
        mod, _ = _reload_llm({"LLM_API_KEY": "k", "FALLBACK_MODEL": ""})
        call_structured = mod.call_structured

        raw = '```json\n{"value": 5}\n```'
        client = MagicMock()
        client.chat.completions.create.return_value = _make_completion(raw)

        with patch("app.llm._cache_get", return_value=None), \
             patch("app.llm._cache_set"):
            result, err = call_structured(client, "m", "sys", "usr", _Simple)

        assert err is None, err
        assert result == _Simple(value=5)
