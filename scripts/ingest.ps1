# Ingest REAL data (yfinance prices + macro, SEC EDGAR filings) for the
# given tickers. Usage:
#   scripts\ingest.ps1
#   scripts\ingest.ps1 -Tickers "NVDA,AAPL"
#   scripts\ingest.ps1 -Tickers "NVDA" -Period "2y" -SkipFilings

param(
    [string]$Tickers = "NVDA,AAPL,MSFT",
    [string]$Period = "5y",
    [switch]$SkipFilings
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: .venv not found. Run scripts\setup.ps1 first."
    exit 1
}

$TickerList = @($Tickers -split "," | ForEach-Object { $_.Trim().ToUpper() } | Where-Object { $_ -ne "" })
if ($TickerList.Count -eq 0) {
    Write-Host "ERROR: no tickers supplied. Example: scripts\ingest.ps1 -Tickers `"NVDA,AAPL`""
    exit 1
}

Write-Host "Ingesting real data for: $($TickerList -join ', ') (period $Period)"
$PipelineArgs = @("-m", "alphadesk.pipelines.run_all", "--tickers") + $TickerList + @("--period", $Period)
if ($SkipFilings) {
    $PipelineArgs += "--skip-filings"
}

Push-Location $Root
& $VenvPython @PipelineArgs
$ExitCode = $LASTEXITCODE
Pop-Location

if ($ExitCode -ne 0) {
    Write-Host "ERROR: ingestion failed (exit $ExitCode). For SEC filings make sure SEC_USER_AGENT in .env contains a real contact email."
    exit $ExitCode
}
Write-Host "Ingestion finished."
