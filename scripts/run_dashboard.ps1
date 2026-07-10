# Start the AlphaDesk Streamlit dashboard (via the venv python).
# Usage: scripts\run_dashboard.ps1 [-Port 8501]

param(
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: .venv not found. Run scripts\setup.ps1 first."
    exit 1
}

Write-Host "Starting dashboard at http://localhost:$Port. Ctrl+C to stop."
Push-Location $Root
& $VenvPython -m streamlit run "alphadesk/dashboard.py" --server.port $Port
Pop-Location
