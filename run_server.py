"""
run_server.py
-------------
Development server entry point.

Usage (from the investdebate/ directory):
    python run_server.py

Then open frontend/index.html in your browser (any file:// URL works since
CORS is open in development).

Or open:
    http://localhost:8000/docs   ← Swagger UI
    http://localhost:8000/health ← Health check
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.api:app",
        host="127.0.0.1",   # localhost only; use 0.0.0.0 only if you need LAN access
        port=8000,
        reload=False,
        log_level="info",
    )
