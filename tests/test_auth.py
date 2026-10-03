"""
tests/test_auth.py
------------------
Unit tests for the auth endpoints and trace ownership.

Covers:
  POST /auth/register — happy path, duplicate (409), short password (400)
  POST /auth/login    — valid, wrong password (401), unknown email (401)
  GET  /auth/me       — valid token, no token (401), expired token (401), garbage token (401)
  GET  /auth/config   — google_client_id field, mock client ID
  POST /auth/google   — 501 when not configured, success path with mocked Google lib
  GET  /traces        — requires auth (401), returns only owner's rows
  GET  /trace/{id}    — requires auth (401), 404 for another user's trace, 404 for unknown

All tests use a temporary SQLite DB so they never touch users.db.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path):
    """
    TestClient pointed at a throw-away SQLite DB.
    Patches app.auth.DB_PATH to a temp file so tests are fully isolated.
    """
    tmp_db = tmp_path / "test_users.db"
    with patch("app.auth.DB_PATH", tmp_db):
        from app.auth import init_db
        init_db()

        from app.api import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


def _register(client, email="alice@x.com", name="Alice", password="hunter42!"):
    """Helper: register a user and return the response JSON."""
    return client.post("/auth/register", json={
        "email": email, "name": name, "password": password,
    }).json()


def _token(client, email="alice@x.com", password="hunter42!"):
    """Helper: register (ignoring 409) then login and return the bearer token."""
    client.post("/auth/register", json={
        "email": email, "name": "Alice", "password": password,
    })
    return client.post("/auth/login", json={
        "email": email, "password": password,
    }).json()["access_token"]


# ── /auth/config ───────────────────────────────────────────────────────────────

class TestAuthConfig:
    def test_returns_google_client_id_field(self, client):
        resp = client.get("/auth/config")
        assert resp.status_code == 200
        assert "google_client_id" in resp.json()

    def test_empty_when_not_configured(self, client):
        with patch("app.auth.GOOGLE_CLIENT_ID", ""):
            resp = client.get("/auth/config")
            assert resp.json()["google_client_id"] == ""

    def test_exposes_client_id_when_configured(self, client):
        with patch("app.auth.GOOGLE_CLIENT_ID", "my-client.apps.googleusercontent.com"):
            resp = client.get("/auth/config")
            assert resp.json()["google_client_id"] == "my-client.apps.googleusercontent.com"


# ── /auth/register ─────────────────────────────────────────────────────────────

class TestRegister:
    PAYLOAD = {"email": "alice@example.com", "name": "Alice", "password": "hunter42!"}

    def test_creates_account_returns_token(self, client):
        resp = client.post("/auth/register", json=self.PAYLOAD)
        assert resp.status_code == 201
        data = resp.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["email"] == "alice@example.com"
        assert data["name"] == "Alice"

    def test_duplicate_email_returns_409(self, client):
        client.post("/auth/register", json=self.PAYLOAD)
        resp = client.post("/auth/register", json=self.PAYLOAD)
        assert resp.status_code == 409

    def test_short_password_returns_400(self, client):
        resp = client.post("/auth/register", json={**self.PAYLOAD, "password": "short"})
        assert resp.status_code == 400

    def test_accepts_any_string_as_email(self, client):
        # email is typed as str (no EmailStr dep); format validation is done
        # by the HTML form on the frontend.
        resp = client.post("/auth/register", json={
            **self.PAYLOAD, "email": "not-an-email@but-still-a-string.ok",
        })
        assert resp.status_code == 201


# ── /auth/login ────────────────────────────────────────────────────────────────

class TestLogin:
    PAYLOAD = {"email": "bob@example.com", "name": "Bob", "password": "s3curePass!"}

    def _reg(self, client):
        client.post("/auth/register", json=self.PAYLOAD)

    def test_valid_credentials_return_token(self, client):
        self._reg(client)
        resp = client.post("/auth/login", json={
            "email": self.PAYLOAD["email"], "password": self.PAYLOAD["password"],
        })
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    def test_wrong_password_returns_401(self, client):
        self._reg(client)
        resp = client.post("/auth/login", json={
            "email": self.PAYLOAD["email"], "password": "wrongpassword",
        })
        assert resp.status_code == 401

    def test_unknown_email_returns_401(self, client):
        # Same error message as wrong password — no user-enumeration leakage
        resp = client.post("/auth/login", json={
            "email": "nobody@example.com", "password": "anything",
        })
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Invalid email or password"


# ── /auth/me ───────────────────────────────────────────────────────────────────

class TestMe:
    def test_me_returns_profile_with_valid_token(self, client):
        data = _register(client, "carol@x.com", "Carol", "mypassword1")
        token = data["access_token"]
        resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        assert resp.json()["email"] == "carol@x.com"
        assert resp.json()["name"] == "Carol"

    def test_me_returns_401_without_token(self, client):
        assert client.get("/auth/me").status_code == 401

    def test_me_returns_401_with_garbage_token(self, client):
        assert client.get(
            "/auth/me", headers={"Authorization": "Bearer notavalidtoken"}
        ).status_code == 401

    def test_me_returns_401_with_expired_token(self, client):
        """Forge a token whose `exp` is in the past and confirm 401."""
        assert client.get(
            "/auth/me", headers={"Authorization": f"Bearer {_make_expired_token()}"}
        ).status_code == 401


def _make_expired_token() -> str:
    """Build a syntactically valid HS256 JWT that has already expired."""
    import jwt as pyjwt
    import app.auth as auth_mod
    payload = {
        "sub": "exp@x.com",
        "name": "Expired",
        "id": 99,
        "exp": int(time.time()) - 60,   # expired 60 seconds ago
    }
    return pyjwt.encode(payload, auth_mod.SECRET_KEY, algorithm="HS256")


# ── /auth/google ───────────────────────────────────────────────────────────────

class TestGoogleSSO:
    def test_returns_501_when_client_id_not_set(self, client):
        with patch("app.auth.GOOGLE_CLIENT_ID", ""):
            resp = client.post("/auth/google", json={"id_token": "fake.token"})
        assert resp.status_code == 501
        assert "GOOGLE_CLIENT_ID" in resp.json()["detail"]

    def test_google_sso_success_with_mocked_verification(self, client):
        """
        Mock google.oauth2.id_token.verify_oauth2_token so no real network call
        is made.  Verifies that we correctly create a user and return a JWT.
        """
        fake_id_info = {
            "email": "google_user@gmail.com",
            "name": "Google User",
            "sub": "google-uid-123",
        }
        with patch("app.auth.GOOGLE_CLIENT_ID", "fake-client-id"), \
             patch("google.oauth2.id_token.verify_oauth2_token", return_value=fake_id_info), \
             patch("google.auth.transport.requests.Request", return_value=MagicMock()):
            resp = client.post("/auth/google", json={"id_token": "mock.token.here"})

        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["email"] == "google_user@gmail.com"
        assert data["name"] == "Google User"

    def test_google_sso_invalid_token_returns_401(self, client):
        """Simulate google-auth raising an exception (bad token)."""
        with patch("app.auth.GOOGLE_CLIENT_ID", "fake-client-id"), \
             patch("google.oauth2.id_token.verify_oauth2_token",
                   side_effect=ValueError("Token invalid")), \
             patch("google.auth.transport.requests.Request", return_value=MagicMock()):
            resp = client.post("/auth/google", json={"id_token": "bad.token"})

        assert resp.status_code == 401


# ── /traces and /trace/{id} — ownership ───────────────────────────────────────

class TestTraceOwnership:
    """
    Tests that /traces and /trace/{id} enforce authentication and ownership.
    We insert fake rows directly into the traces table rather than running
    a full debate (which would require LLM calls).
    """

    def _insert_trace(self, db_path: Path, run_id: str, user_id: int,
                      ticker: str = "TEST") -> None:
        """Write a minimal trace row directly to the DB."""
        import sqlite3, datetime
        state = {"ticker": ticker, "run_id": run_id, "trace": [], "fetch_errors": []}
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """INSERT INTO traces (id, user_id, ticker, verdict, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (run_id, user_id, ticker, "HOLD",
                 json.dumps(state),
                 datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            conn.commit()

    def test_traces_requires_auth(self, client):
        assert client.get("/traces").status_code == 401

    def test_trace_by_id_requires_auth(self, client):
        assert client.get("/trace/some-fake-id").status_code == 401

    def test_traces_returns_empty_for_new_user(self, client):
        token = _token(client, "new@x.com", "newpass1")
        resp = client.get("/traces", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        assert resp.json() == []

    def test_traces_returns_only_owners_rows(self, client, tmp_path):
        """
        Alice and Bob each have one trace; each should only see their own.
        Uses the same tmp_path DB that the client fixture already initialised.
        """
        import app.auth as auth_mod

        # Re-register both users to get their IDs
        alice_data = _register(client, "alice2@x.com", "Alice2", "alicepass1")
        bob_data   = _register(client, "bob2@x.com",   "Bob2",   "bobpass12")

        # Decode tokens to get user IDs
        import jwt as pyjwt
        alice_id = pyjwt.decode(alice_data["access_token"], auth_mod.SECRET_KEY,
                                algorithms=["HS256"])["id"]
        bob_id   = pyjwt.decode(bob_data["access_token"],   auth_mod.SECRET_KEY,
                                algorithms=["HS256"])["id"]

        # Insert one trace per user directly into the DB
        db_path = auth_mod.DB_PATH
        self._insert_trace(db_path, "run-alice-1", alice_id, "AAPL")
        self._insert_trace(db_path, "run-bob-1",   bob_id,   "MSFT")

        # Alice's /traces should only return her trace
        alice_resp = client.get("/traces", headers={
            "Authorization": f"Bearer {alice_data['access_token']}"
        })
        assert alice_resp.status_code == 200
        ids = [r["id"] for r in alice_resp.json()]
        assert "run-alice-1" in ids
        assert "run-bob-1"   not in ids

        # Bob's /traces should only return his trace
        bob_resp = client.get("/traces", headers={
            "Authorization": f"Bearer {bob_data['access_token']}"
        })
        assert bob_resp.status_code == 200
        ids = [r["id"] for r in bob_resp.json()]
        assert "run-bob-1"   in ids
        assert "run-alice-1" not in ids

    def test_trace_returns_404_for_another_users_run(self, client):
        """Alice cannot fetch Bob's trace — gets 404, not 403."""
        import app.auth as auth_mod
        import jwt as pyjwt

        alice_data = _register(client, "alice3@x.com", "Alice3", "alicepass2")
        bob_data   = _register(client, "bob3@x.com",   "Bob3",   "bobpass22")

        bob_id = pyjwt.decode(bob_data["access_token"], auth_mod.SECRET_KEY,
                              algorithms=["HS256"])["id"]
        db_path = auth_mod.DB_PATH
        self._insert_trace(db_path, "run-bob-secret", bob_id, "TSLA")

        # Alice tries to access Bob's trace
        resp = client.get("/trace/run-bob-secret", headers={
            "Authorization": f"Bearer {alice_data['access_token']}"
        })
        assert resp.status_code == 404

    def test_trace_returns_404_for_unknown_run(self, client):
        token = _token(client, "dave@x.com", "davepass1")
        resp = client.get("/trace/does-not-exist", headers={
            "Authorization": f"Bearer {token}"
        })
        assert resp.status_code == 404

    def test_trace_returns_state_for_owner(self, client):
        """Owner can read their own trace."""
        import app.auth as auth_mod
        import jwt as pyjwt

        data = _register(client, "eve@x.com", "Eve", "evepasswd1")
        uid  = pyjwt.decode(data["access_token"], auth_mod.SECRET_KEY,
                            algorithms=["HS256"])["id"]
        self._insert_trace(auth_mod.DB_PATH, "run-eve-1", uid, "NVDA")

        resp = client.get("/trace/run-eve-1", headers={
            "Authorization": f"Bearer {data['access_token']}"
        })
        assert resp.status_code == 200
        assert resp.json()["ticker"] == "NVDA"
