# AlphaDesk end-to-end demo: verify setup, seed offline sample data if the
# warehouse is missing, then run a full multi-agent analysis of NVDA.
# Usage: scripts\demo.ps1 [-Ticker NVDA]

param(
    [string]$Ticker = "NVDA"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

# ------------------------------------------------------------ setup check --
if (-not (Test-Path $VenvPython)) {
    Write-Host "No .venv found; running scripts\setup.ps1 first..."
    & (Join-Path $PSScriptRoot "setup.ps1")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: setup failed; cannot continue the demo."
        exit 1
    }
}

# ----------------------------------------------------- seed data if needed --
# Only relevant for the default embedded DuckDB warehouse; when DATABASE_URL
# points at PostgreSQL the seeder is skipped (run it manually if needed).
$DuckDb = Join-Path $Root "data\market.duckdb"
if (-not (Test-Path $DuckDb)) {
    Write-Host "No local warehouse found; seeding offline sample data..."
    Push-Location $Root
    & $VenvPython -m alphadesk.sample_data --tickers NVDA AAPL MSFT
    $SeedExit = $LASTEXITCODE
    Pop-Location
    if ($SeedExit -ne 0) {
        Write-Host "ERROR: sample data seeding failed (exit $SeedExit)."
        exit 1
    }
} else {
    Write-Host "Warehouse found at data\market.duckdb, skipping seed."
}

# ------------------------------------------------------------ run analysis --
Write-Host ""
Write-Host "Running multi-agent analysis for $Ticker..."
Push-Location $Root
& $VenvPython -m alphadesk.analyze $Ticker
$ExitCode = $LASTEXITCODE
Pop-Location

if ($ExitCode -ne 0) {
    Write-Host "ERROR: analysis failed (exit $ExitCode)."
    exit $ExitCode
}
Write-Host ""
Write-Host "Demo complete. Try scripts\run_api.ps1 and scripts\run_dashboard.ps1 next."
