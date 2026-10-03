"""
tests/conftest.py
-----------------
Session-scoped safety fixtures that apply to every test automatically.

1. no_real_env  — blanks all LLM provider env vars so a real .env on the
   developer's machine cannot leak API keys or model names into tests.
   Tests that need specific env values must set them explicitly with
   monkeypatch or patch.dict.

2. block_network — replaces socket.socket with a stub that raises
   RuntimeError on any real network connection attempt.  Any test that
   makes an unmocked HTTP call will fail immediately with a clear message
   rather than silently hitting a live API.

   The ASGI TestClient (test_api.py) uses an in-process transport and
   never opens a real socket, so it is unaffected.  feedparser, yfinance,
   requests, and httpx all go through socket and will be blocked unless
   the test mocks them at the call site.
"""

from __future__ import annotations

import socket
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
)


@pytest.fixture(autouse=True, scope="function")
def no_real_env(monkeypatch):
    """
    Blank every LLM / provider env var for the duration of each test.
    Prevents a developer's real .env from leaking keys or model names.
    Tests that need a specific value set it with monkeypatch.setenv().
    """
    for var in _LLM_ENV_VARS:
        monkeypatch.setenv(var, "")


# ── Socket-level network blocker ──────────────────────────────────────────────

_REAL_SOCKET = socket.socket


class _NetworkGuardSocket(_REAL_SOCKET):
    """
    Subclass of the real socket.socket that raises on connect() for
    AF_INET / AF_INET6 families — i.e. any outbound TCP/UDP call to the
    internet or localhost.  Unix-domain sockets (AF_UNIX) and pipes used
    internally by Python's asyncio / pytest-asyncio are left alone.
    """

    _BLOCKED_FAMILIES = {socket.AF_INET, socket.AF_INET6}

    def connect(self, address):
        if self.family in self._BLOCKED_FAMILIES:
            raise RuntimeError(
                "Real network call blocked in tests — mock the HTTP client or "
                "feedparser/yfinance/requests call explicitly.\n"
                f"  address={address}"
            )
        return super().connect(address)

    def connect_ex(self, address):
        if self.family in self._BLOCKED_FAMILIES:
            raise RuntimeError(
                "Real network call blocked in tests.\n"
                f"  address={address}"
            )
        return super().connect_ex(address)


@pytest.fixture(autouse=True, scope="function")
def block_network(request):
    """
    Block outbound TCP/UDP connections (AF_INET / AF_INET6) for every test.
    Unix-domain and internal async pipes are unaffected.

    To opt out (should be extremely rare — prefer mocking):
        @pytest.mark.allow_network
    """
    if request.node.get_closest_marker("allow_network"):
        yield
        return

    with patch("socket.socket", _NetworkGuardSocket):
        yield


def pytest_configure(config):
    """Register the allow_network marker so pytest doesn't warn."""
    config.addinivalue_line(
        "markers",
        "allow_network: allow real socket connections (use only when unavoidable)",
    )
