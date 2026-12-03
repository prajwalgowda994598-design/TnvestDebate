"""
run_server.py
-------------
Development server entry point.

Adds the investdebate/ directory to sys.path so `app.*` imports resolve
regardless of which directory the script is launched from.

Usage — run from ANYWHERE:

    # Option 1: use the venv Python directly (recommended)
    "C:\\Users\\M M PRAJWAL\\Desktop\\financial Adviser\\investdebate\\.venv\\Scripts\\python.exe" ^
        "C:\\Users\\M M PRAJWAL\\Desktop\\financial Adviser\\investdebate\\run_server.py"

    # Option 2: activate the venv first, then run
    cd "C:\\Users\\M M PRAJWAL\\Desktop\\financial Adviser\\investdebate"
    .venv\\Scripts\\Activate.ps1
    python run_server.py

Then open:
    http://localhost:8000/          ← Frontend (InvestDebate SPA)
    http://localhost:8000/docs      ← Swagger UI (FastAPI interactive docs)
    http://localhost:8000/health    ← Health check

For the quickest start, double-click start.ps1 in the investdebate/ folder.
"""

import os
import sys

# Insert this file's parent directory (investdebate/) at the front of sys.path
# so `import app` resolves to investdebate/app — works from any cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.api:app",
        host="127.0.0.1",
        port=8000,
        reload=True,                # auto-restart on code changes
        reload_dirs=[_HERE],        # watch the investdebate/ directory
        log_level="info",
    )
