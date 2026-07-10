# AlphaDesk one-shot setup (idempotent, Windows PowerShell 5.1 compatible).
# Creates .venv, installs requirements, prepares .env, seeds offline sample
# data. Safe to re-run at any time.

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "== AlphaDesk setup =="
Write-Host "Project root: $Root"

# ---------------------------------------------------------------- venv ----
if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/4] Creating virtual environment (.venv)..."
    $BasePython = $null
    $Launcher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($null -ne $Launcher) {
        & py -3.11 -m venv (Join-Path $Root ".venv")
        if ($LASTEXITCODE -eq 0) { $BasePython = "py -3.11" }
    }
    if ($null -eq $BasePython) {
        & python -m venv (Join-Path $Root ".venv")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: could not create .venv. Install Python 3.11+ and ensure 'py' or 'python' is on PATH."
            exit 1
        }
    }
} else {
    Write-Host "[1/4] Virtual environment already exists, skipping."
}

# -------------------------------------------------------- dependencies ----
Write-Host "[2/4] Installing requirements (this can take a few minutes)..."
& $VenvPython -m pip install --upgrade pip --quiet
& $VenvPython -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: pip install failed. Check your network/proxy settings and re-run scripts\setup.ps1."
    exit 1
}

# ------------------------------------------------------------------ .env --
$EnvFile = Join-Path $Root ".env"
$EnvExample = Join-Path $Root ".env.example"
if (-not (Test-Path $EnvFile)) {
    Write-Host "[3/4] Creating .env from .env.example..."
    Copy-Item $EnvExample $EnvFile
} else {
    Write-Host "[3/4] .env already exists, leaving it untouched."
}

# ----------------------------------------------------------- sample data --
Write-Host "[4/4] Seeding offline sample data (NVDA, AAPL, MSFT)..."
Push-Location $Root
& $VenvPython -m alphadesk.sample_data --tickers NVDA AAPL MSFT
$SeedExit = $LASTEXITCODE
Pop-Location
if ($SeedExit -ne 0) {
    Write-Host "ERROR: sample data seeding failed (exit $SeedExit). Fix the error above and re-run."
    exit 1
}

Write-Host ""
Write-Host "== Setup complete. Next steps =="
Write-Host "  1. Run the demo analysis:        scripts\demo.ps1"
Write-Host "  2. Ingest REAL market data:      scripts\ingest.ps1 -Tickers `"NVDA,AAPL,MSFT`""
Write-Host "  3. Start the API (port 8000):    scripts\run_api.ps1"
Write-Host "  4. Start the dashboard (8501):   scripts\run_dashboard.ps1"
Write-Host "  Optional: edit .env to configure PostgreSQL, Qdrant server or an LLM provider."
