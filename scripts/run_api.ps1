# Start the AlphaDesk FastAPI service with uvicorn (via the venv python).
# Usage: scripts\run_api.ps1 [-BindHost 127.0.0.1] [-Port 8000]

param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: .venv not found. Run scripts\setup.ps1 first."
    exit 1
}

Write-Host "Starting API at http://${BindHost}:$Port (docs at /docs). Ctrl+C to stop."
Push-Location $Root
& $VenvPython -m uvicorn alphadesk.api:app --host $BindHost --port $Port
Pop-Location
