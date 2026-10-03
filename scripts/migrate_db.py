"""
scripts/migrate_db.py
---------------------
One-time migration: adds the `traces` table to an existing users.db that
was created before Phase A (before the traces table was introduced).

Safe to run multiple times — CREATE TABLE IF NOT EXISTS is a no-op if the
table already exists.

Usage (from the investdebate/ directory):
    python scripts/migrate_db.py
"""

import sqlite3
import sys
from pathlib import Path

# Resolve DB path the same way auth.py does
DB_PATH = Path(__file__).parent.parent / "users.db"

if not DB_PATH.exists():
    print(f"No database found at {DB_PATH} — nothing to migrate.")
    sys.exit(0)

with sqlite3.connect(DB_PATH) as conn:
    # Check what tables already exist
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    print(f"Existing tables: {sorted(tables)}")

    if "traces" in tables:
        print("traces table already exists — no migration needed.")
        sys.exit(0)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS traces (
            id         TEXT    PRIMARY KEY,
            user_id    INTEGER,
            ticker     TEXT    NOT NULL,
            verdict    TEXT,
            state_json TEXT    NOT NULL,
            created_at TEXT    NOT NULL
        )
    """)
    conn.commit()

print("Migration complete — traces table created.")
