# start.ps1
# ---------
# One-click dev server launcher for InvestDebate.
# Double-click this file in Explorer, or run it from any PowerShell window:
#
#   & "C:\Users\M M PRAJWAL\Desktop\financial Adviser\investdebate\start.ps1"
#
# What it does:
#   1. Resolves the investdebate/ directory from this script's own location
#      (works regardless of your current working directory).
#   2. Activates the .venv so the correct Python + packages are used.
#   3. Launches run_server.py, which starts uvicorn with --reload on port 8000.
#   4. Opens http://localhost:8000 in your default browser after a 2-second delay.

$ErrorActionPreference = "Stop"

# ── Resolve paths ──────────────────────────────────────────────────────────────
$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Definition
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$RunScript  = Join-Path $ScriptDir "run_server.py"

# ── Sanity checks ──────────────────────────────────────────────────────────────
if (-not (Test-Path $VenvPython)) {
    Write-Error @"
Virtual environment not found at:
  $VenvPython

Create it first:
  cd "$ScriptDir"
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install -r requirements.txt
"@
    exit 1
}

if (-not (Test-Path $RunScript)) {
    Write-Error "run_server.py not found at: $RunScript"
    exit 1
}

# ── Launch server ──────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "  InvestDebate — starting dev server" -ForegroundColor Green
Write-Host "  Python : $VenvPython"               -ForegroundColor Cyan
Write-Host "  Script : $RunScript"                -ForegroundColor Cyan
Write-Host ""
Write-Host "  Frontend : http://localhost:8000/"   -ForegroundColor Yellow
Write-Host "  API Docs : http://localhost:8000/docs" -ForegroundColor Yellow
Write-Host "  Health   : http://localhost:8000/health" -ForegroundColor Yellow
Write-Host ""
Write-Host "  Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""

# Open the browser after a short delay (server needs time to start)
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 3
    Start-Process "http://localhost:8000"
} | Out-Null

# Run the server (blocking — stays open until Ctrl+C)
& $VenvPython $RunScript
