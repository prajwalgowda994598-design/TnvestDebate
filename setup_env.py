"""
setup_env.py
------------
One-time helper: generates .env from .env.example with a real JWT secret.

Usage (from the investdebate/ directory):
    python setup_env.py

After running this, edit .env and paste your real OPENROUTER_API_KEY.
"""

import secrets
import shutil
from pathlib import Path

HERE = Path(__file__).parent
EXAMPLE = HERE / ".env.example"
ENV     = HERE / ".env"

if ENV.exists():
    print(f".env already exists at {ENV} — not overwriting.")
    print("Delete it first if you want to regenerate.")
else:
    text = EXAMPLE.read_text(encoding="utf-8")
    # Inject a real random secret
    real_secret = secrets.token_urlsafe(48)
    text = text.replace(
        "JWT_SECRET=change-me-generate-a-real-secret",
        f"JWT_SECRET={real_secret}",
    )
    ENV.write_text(text, encoding="utf-8")
    print(f"Created {ENV}")
    print(f"  JWT_SECRET = {real_secret[:16]}…  (truncated for display)")
    print()
    print("Next steps:")
    print("  1. Edit .env and set OPENROUTER_API_KEY to your real key.")
    print("     Get a free key at https://openrouter.ai")
    print("  2. Optionally set EDGAR_USER_AGENT to your email.")
    print("  3. Run:  python run_server.py")
