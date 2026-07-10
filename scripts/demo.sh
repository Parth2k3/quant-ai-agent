#!/usr/bin/env bash
# AlphaDesk end-to-end demo for mac/linux: setup check, seed sample data if
# the warehouse is missing, then analyze a ticker (default NVDA).
set -euo pipefail

TICKER="${1:-NVDA}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT/.venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
    echo "No .venv found; running scripts/setup.sh first..."
    "$ROOT/scripts/setup.sh"
fi

cd "$ROOT"
if [ ! -f "$ROOT/data/market.duckdb" ]; then
    echo "No local warehouse found; seeding offline sample data..."
    "$VENV_PY" -m alphadesk.sample_data --tickers NVDA AAPL MSFT
else
    echo "Warehouse found at data/market.duckdb, skipping seed."
fi

echo ""
echo "Running multi-agent analysis for $TICKER..."
"$VENV_PY" -m alphadesk.analyze "$TICKER"

echo ""
echo "Demo complete."
