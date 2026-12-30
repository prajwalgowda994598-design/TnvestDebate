"""
Standalone helper: generate fern/openapi.json from the FastAPI app.
Run from the investdebate/ directory:
  python gen_openapi.py
"""
import json
import os
import sys

os.environ.setdefault("SECRET_KEY", "generate-at-runtime-pad-pad-pad!")
os.environ.setdefault("REQUIRE_AUTH", "true")
sys.path.insert(0, ".")

from app.api import app  # noqa: E402

spec = app.openapi()
out = "fern/openapi.json"
os.makedirs("fern", exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(spec, f, indent=2)

routes = list(spec.get("paths", {}).keys())
print(f"Written {out}")
print(f"Routes ({len(routes)}):")
for r in sorted(routes):
    print(f"  {r}")
