#!/usr/bin/env bash
# AlphaDesk one-shot setup for mac/linux (idempotent).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT/.venv/bin/python"

echo "== AlphaDesk setup =="

if [ ! -x "$VENV_PY" ]; then
    echo "[1/4] Creating virtual environment (.venv)..."
    python3 -m venv "$ROOT/.venv"
else
    echo "[1/4] Virtual environment already exists, skipping."
fi

echo "[2/4] Installing requirements (this can take a few minutes)..."
"$VENV_PY" -m pip install --upgrade pip --quiet
"$VENV_PY" -m pip install -r "$ROOT/requirements.txt"

if [ ! -f "$ROOT/.env" ]; then
    echo "[3/4] Creating .env from .env.example..."
    cp "$ROOT/.env.example" "$ROOT/.env"
else
    echo "[3/4] .env already exists, leaving it untouched."
fi

echo "[4/4] Seeding offline sample data (NVDA, AAPL, MSFT)..."
cd "$ROOT"
"$VENV_PY" -m alphadesk.sample_data --tickers NVDA AAPL MSFT

echo ""
echo "== Setup complete. Next steps =="
echo "  1. Demo analysis:      scripts/demo.sh"
echo "  2. Real ingestion:     $VENV_PY -m alphadesk.pipelines.run_all --tickers NVDA AAPL MSFT"
echo "  3. API (port 8000):    $VENV_PY -m uvicorn alphadesk.api:app --port 8000"
echo "  4. Dashboard (8501):   $VENV_PY -m streamlit run alphadesk/dashboard.py"
