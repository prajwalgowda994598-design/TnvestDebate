"""
app/auth.py
-----------
Lightweight JWT-based auth layer.

Two flows:
  1. Email/password  — POST /auth/register, POST /auth/login
  2. Google SSO      — POST /auth/google  (verifies the GIS id_token, issues our own JWT)

All tokens are signed HS256 JWTs with a configurable SECRET_KEY.
Users are stored in a local SQLite file (users.db) via the stdlib sqlite3 module
— no ORM dependency needed for a portfolio demo.

Dependency injection:
  Use  `user = Depends(current_user)`  on any route that requires auth.
  Returns the decoded JWT payload dict: {"sub": email, "name": str, "id": int}

Environment variables (all read from .env):
  SECRET_KEY          — JWT signing secret (generate with: python -c "import secrets; print(secrets.token_hex(32))")
  JWT_EXPIRE_MINUTES  — token lifetime in minutes (default: 60*24 = 1440 = 1 day)
  GOOGLE_CLIENT_ID    — OAuth 2.0 Client ID from Google Cloud Console
                        Leave blank to disable Google SSO entirely.

TODO (for you to complete):
  1. Go to https://console.cloud.google.com/apis/credentials
  2. Create a project → APIs & Services → Credentials → Create OAuth client ID
  3. Application type: Web application
  4. Authorised JavaScript origins: http://localhost:8000
  5. Copy the Client ID (ends in .apps.googleusercontent.com)
  6. Add to .env:  GOOGLE_CLIENT_ID=your-client-id.apps.googleusercontent.com
  7. Add to .env:  SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional

import jwt                   # PyJWT
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

load_dotenv()

log = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────

# Accept either SECRET_KEY or JWT_SECRET so the variable name in .env.example
# is consistent with the auth module's documentation.
# The fallback is padded to 32 bytes to satisfy PyJWT's minimum key-length for HS256.
SECRET_KEY: str = (
    os.getenv("SECRET_KEY")
    or os.getenv("JWT_SECRET")
    or "change-me-in-production-pad-pad-!"   # exactly 32 bytes
)
JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", str(60 * 24)))
GOOGLE_CLIENT_ID: str = os.getenv("GOOGLE_CLIENT_ID", "")

DB_PATH = Path(__file__).parent.parent / "users.db"

router = APIRouter(prefix="/auth", tags=["auth"])
_bearer = HTTPBearer(auto_error=False)

# ── Database ───────────────────────────────────────────────────────────────────

def init_db() -> None:
    """
    Create the users and traces tables if they don't exist.

    Safe to call against an existing DB — uses CREATE TABLE IF NOT EXISTS so
    existing rows are never touched.  Also handles the case where users.db was
    created before the traces table was added (i.e. an old database that only
    has the users table): in that case the traces table is created without error.
    """
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                email    TEXT    UNIQUE NOT NULL,
                name     TEXT    NOT NULL,
                pw_hash  TEXT,           -- NULL for Google SSO users
                provider TEXT    NOT NULL DEFAULT 'email'
            )
        """)
        # Traces table: one row per completed debate run.
        # user_id is nullable so anonymous runs (REQUIRE_AUTH=false) are still saved.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                id         TEXT    PRIMARY KEY,   -- run_id (UUID)
                user_id    INTEGER,               -- FK → users.id, NULL for anon
                ticker     TEXT    NOT NULL,
                verdict    TEXT,                  -- BUY / HOLD / AVOID
                state_json TEXT    NOT NULL,       -- full GraphState as JSON
                created_at TEXT    NOT NULL        -- ISO-8601 UTC
            )
        """)
        conn.commit()
    log.info("Auth DB ready at %s", DB_PATH)


# ── Trace persistence ──────────────────────────────────────────────────────────

def save_trace(run_id: str, ticker: str, verdict: Optional[str],
               state_json: str, user_id: Optional[int]) -> None:
    """Persist a completed run to the traces table."""
    import datetime
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO traces
               (id, user_id, ticker, verdict, state_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run_id, user_id, ticker, verdict, state_json, created_at),
        )
        conn.commit()


def get_traces(user_id: int) -> list[dict]:
    """Return summary rows for all traces owned by user_id, newest first."""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """SELECT id, ticker, verdict, created_at
               FROM traces WHERE user_id = ?
               ORDER BY created_at DESC""",
            (user_id,),
        ).fetchall()
    return [
        {"id": r[0], "ticker": r[1], "verdict": r[2], "created_at": r[3]}
        for r in rows
    ]


def get_trace_by_id(run_id: str, user_id: int) -> Optional[dict]:
    """
    Return the full state_json for a trace if it belongs to user_id.
    Returns None if not found or if it belongs to a different user.
    """
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT state_json, user_id FROM traces WHERE id = ?",
            (run_id,),
        ).fetchone()
    if row is None:
        return None
    # Guard: never expose another user's trace
    if row[1] != user_id:
        return None
    return {"state_json": row[0]}


def _get_user_by_email(email: str) -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT id, email, name, pw_hash, provider FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    if row is None:
        return None
    return {"id": row[0], "email": row[1], "name": row[2], "pw_hash": row[3], "provider": row[4]}


def _create_user(email: str, name: str, pw_hash: Optional[str], provider: str) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO users (email, name, pw_hash, provider) VALUES (?, ?, ?, ?)",
            (email, name, pw_hash, provider),
        )
        conn.commit()
        return cur.lastrowid


# ── Password hashing ───────────────────────────────────────────────────────────

def _hash_password(password: str) -> str:
    """PBKDF2-HMAC-SHA256 with a fixed salt derived from SECRET_KEY.
    Good enough for a local portfolio demo; use bcrypt in production."""
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        SECRET_KEY.encode(),
        iterations=260_000,
    )
    return dk.hex()


def _verify_password(plain: str, hashed: str) -> bool:
    return hmac.compare_digest(_hash_password(plain), hashed)


# ── JWT helpers ────────────────────────────────────────────────────────────────

def _issue_token(user_id: int, email: str, name: str) -> str:
    payload = {
        "sub":  email,
        "name": name,
        "id":   user_id,
        "exp":  int(time.time()) + JWT_EXPIRE_MINUTES * 60,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def _decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


# ── Dependency: current_user ───────────────────────────────────────────────────

def current_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> dict:
    """
    FastAPI dependency.  Use as:
        @app.post("/analyze")
        async def analyze(req: ..., user = Depends(current_user)):
            ...  # user["id"], user["sub"] (email), user["name"]
    Returns 401 if no valid bearer token is present.
    """
    if creds is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return _decode_token(creds.credentials)


# ── Schemas ────────────────────────────────────────────────────────────────────

class RegisterIn(BaseModel):
    """Request body for POST /auth/register."""

    email: str   # validated as email by the HTML form; kept as str to avoid email-validator dep
    name: str
    password: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"email": "alice@example.com", "name": "Alice", "password": "s3cr3t!!"}
            ]
        }
    }


class LoginIn(BaseModel):
    """Request body for POST /auth/login."""

    email: str
    password: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"email": "alice@example.com", "password": "s3cr3t!!"}
            ]
        }
    }


class GoogleIn(BaseModel):
    """Request body for POST /auth/google."""

    id_token: str   # GIS credential returned by google.accounts.id.initialize callback

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"id_token": "<Google Identity Services credential string>"}
            ]
        }
    }


class AuthOut(BaseModel):
    """JWT response returned by all /auth/* sign-in endpoints."""

    access_token: str
    token_type: str = "bearer"
    name: str
    email: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                    "token_type": "bearer",
                    "name": "Alice",
                    "email": "alice@example.com",
                }
            ]
        }
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@router.post(
    "/register",
    response_model=AuthOut,
    status_code=201,
    summary="Register a new account",
    description=(
        "Create a new email/password account and return a signed JWT. "
        "Password must be at least 8 characters. Returns 409 if the email is already registered."
    ),
    tags=["auth"],
)
def register(body: RegisterIn) -> AuthOut:
    if len(body.password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")
    if _get_user_by_email(body.email):
        raise HTTPException(status_code=409, detail="Email already registered")
    uid = _create_user(body.email, body.name, _hash_password(body.password), "email")
    token = _issue_token(uid, body.email, body.name)
    return AuthOut(access_token=token, name=body.name, email=body.email)


@router.post(
    "/login",
    response_model=AuthOut,
    summary="Sign in with email and password",
    description="Verify credentials and return a signed JWT. Returns 401 on invalid email or password.",
    tags=["auth"],
)
def login(body: LoginIn) -> AuthOut:
    user = _get_user_by_email(body.email)
    if not user or not user["pw_hash"] or not _verify_password(body.password, user["pw_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = _issue_token(user["id"], user["email"], user["name"])
    return AuthOut(access_token=token, name=user["name"], email=user["email"])


@router.post(
    "/google",
    response_model=AuthOut,
    summary="Sign in with Google",
    description=(
        "Verify a Google Identity Services `id_token` and issue our own JWT. "
        "Requires `GOOGLE_CLIENT_ID` to be set in `.env`; returns 501 otherwise. "
        "Creates a new user account automatically on first sign-in."
    ),
    tags=["auth"],
)
def google_sso(body: GoogleIn) -> AuthOut:
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(
            status_code=501,
            detail="Google SSO is not configured. Set GOOGLE_CLIENT_ID in .env.",
        )

    # Verify the token with Google's public keys via the google-auth library.
    # We import here so the rest of auth.py works even if google-auth isn't installed.
    try:
        from google.oauth2 import id_token as google_id_token
        from google.auth.transport import requests as google_requests
        id_info = google_id_token.verify_oauth2_token(
            body.id_token,
            google_requests.Request(),
            GOOGLE_CLIENT_ID,
        )
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="google-auth package not installed. Run: pip install google-auth",
        )
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Google token verification failed: {exc}")

    email = id_info["email"]
    name  = id_info.get("name", email.split("@")[0])

    user = _get_user_by_email(email)
    if user is None:
        uid = _create_user(email, name, None, "google")
    else:
        uid = user["id"]
        name = user["name"]

    token = _issue_token(uid, email, name)
    return AuthOut(access_token=token, name=name, email=email)


@router.get(
    "/me",
    summary="Get current user profile",
    description="Return `{id, email, name}` for the authenticated user. Requires a valid Bearer JWT.",
    tags=["auth"],
)
def me(user: dict = Depends(current_user)) -> dict:
    return {"id": user["id"], "email": user["sub"], "name": user["name"]}


@router.get(
    "/config",
    summary="Public auth configuration",
    description=(
        "Return public auth config consumed by the SPA. "
        "Currently exposes `google_client_id` (empty string when Google SSO is not configured). "
        "No authentication required."
    ),
    tags=["auth"],
)
def auth_config() -> dict:
    return {"google_client_id": GOOGLE_CLIENT_ID or ""}
