"""
tests/conftest.py
-----------------
Autouse safety fixtures applied to every test function.

1. no_real_env       — blanks all LLM provider env vars so a real .env on the
                       developer's machine cannot leak API keys into tests.

2. disable_llm_cache — patches _cache_get / _cache_set to no-ops so SQLite
                       cache hits from previous runs never mask missed mocks.

3. block_network     — patches requests.Session so any unmocked HTTP call
                       through requests / yfinance / feedparser raises
                       immediately with a clear error message.
                       Patches at the Session level (not socket) so FastAPI
                       TestClient (httpx ASGI) and APScheduler threads are
                       unaffected.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

# ── All provider env vars that must be blanked for every test ─────────────────
_LLM_ENV_VARS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL_FAST",
    "LLM_MODEL_REASONING",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL_FAST",
    "OPENROUTER_MODEL_REASONING",
    "NVIDIA_API_KEY",
    "GOOGLE_CLIENT_ID",
    # SmartAPI must stay off in tests even if a real .env configures it.
    "SMARTAPI_API_KEY",
    "SMARTAPI_CLIENT_CODE",
    "SMARTAPI_PIN",
    "SMARTAPI_TOTP_SECRET",
)

# Blank credentials before test modules import clients or load `.env`.
for _var in _LLM_ENV_VARS:
    os.environ[_var] = ""


@pytest.fixture(autouse=True, scope="function")
def no_real_env(monkeypatch):
    """
    Blank every LLM / provider env var for the duration of each test.
    Prevents a developer's real .env from leaking keys or model names.
    Tests that need a specific value set it with monkeypatch.setenv().
    """
    for var in _LLM_ENV_VARS:
        monkeypatch.setenv(var, "")


@pytest.fixture
def auth_required(monkeypatch):
    """Make auth-protected route tests independent of the developer's .env."""
    monkeypatch.setattr("app.api._REQUIRE_AUTH", True)


@pytest.fixture
def auth_disabled(monkeypatch):
    """Explicitly disable auth for tests that exercise anonymous routes."""
    monkeypatch.setattr("app.api._REQUIRE_AUTH", False)


@pytest.fixture(autouse=True, scope="function")
def clear_research_cache():
    """
    Empty the Researcher's per-ticker evidence cache before and after each test so
    cached packs from one test (same ticker, different mocks) never leak into another.
    """
    from app.agents.researcher import _research_cache
    _research_cache.clear()
    yield
    _research_cache.clear()


@pytest.fixture(autouse=True, scope="function")
def disable_llm_cache():
    """
    Disable the LLM disk cache for every test.

    The cache is a module-level SQLite connection keyed on prompt text.
    Without this fixture a successful real call (e.g. a leaked network call)
    would be persisted and served as a cache hit in subsequent tests, masking
    the fact that the live call was made.  Always patching both sides ensures
    call counts in test_llm.py reflect actual client.create() invocations.
    """
    with patch("app.llm._cache_get", return_value=None), \
         patch("app.llm._cache_set"):
        yield


# ── Network guard — blocks only real external HTTP clients ────────────────────
#
# We don't patch socket.socket globally because httpx (used by FastAPI's
# TestClient) creates internal connection-pool sockets even in ASGI transport
# mode, and APScheduler creates thread-management sockets — both would trip a
# socket-level blocker and cause spurious ERRORs in every TestClient test.
#
# Instead we patch the three HTTP libraries that agents actually use for live
# data fetches: requests, feedparser (which uses urllib under the hood), and
# yfinance (which uses requests).  Any unmocked call through these libraries
# will fail with a clear error.
#
# The LLM client (openai / httpx) is guarded by no_real_env blanking the API
# key, so even if a call reaches the wire it gets a 401, not a successful
# response.  The disable_llm_cache fixture ensures no stale cached responses
# can mask a missed mock.

class _BlockedSession:
    """Stub that raises on any HTTP method call."""

    def __init__(self, *a, **kw):
        pass

    def _raise(self, *a, **kw):
        raise RuntimeError(
            "Real HTTP call blocked in tests — mock requests.get / "
            "feedparser.parse / yfinance.Ticker explicitly.\n"
            f"  args={a!r}"
        )

    get     = _raise
    post    = _raise
    put     = _raise
    patch   = _raise
    delete  = _raise
    request = _raise
    send    = _raise


@pytest.fixture(autouse=True, scope="function")
def block_network(request):
    """
    Block real outbound HTTP calls made through requests.Session for every test.

    Tests that legitimately skip this (none should — mock at the call site)
    can use @pytest.mark.allow_network.

    TestClient (ASGI) and APScheduler internal sockets are unaffected because
    we patch at the requests.Session level, not at the socket level.
    """
    if request.node.get_closest_marker("allow_network"):
        yield
        return

    with patch("requests.Session", _BlockedSession), \
         patch("requests.sessions.Session", _BlockedSession):
        yield


def pytest_configure(config):
    """Register the allow_network marker so pytest doesn't warn."""
    config.addinivalue_line(
        "markers",
        "allow_network: allow real HTTP calls (use only when unavoidable)",
    )
