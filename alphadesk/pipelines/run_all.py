"""CLI orchestrator: run the prices, macro, and SEC filings pipelines together.

Usage:
    python -m alphadesk.pipelines.run_all --tickers NVDA AAPL --period 5y
    python -m alphadesk.pipelines.run_all --tickers NVDA --skip-filings
    python -m alphadesk.pipelines.run_all --tickers NVDA --max-filings 4

Each step runs independently; a per-step summary table is printed at the end.
Exits 1 only when every executed step failed.
"""
from __future__ import annotations

import argparse
import sys

from alphadesk.pipelines.macro_data import ingest_macro
from alphadesk.pipelines.market_data import ingest_prices
from alphadesk.pipelines.sec_filings import ingest_filings

_OK = "OK"
_FAILED = "FAILED"
_SKIPPED = "SKIPPED"


def _short(message: str, limit: int = 90) -> str:
    """Single-line, truncated error text for the summary table."""
    flat = " ".join(str(message).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _run_filings(tickers: list[str], max_filings: int) -> tuple[str, str]:
    """Run the filings pipeline per ticker; fail only if every ticker fails."""
    chunks = 0
    errors: list[str] = []
    for tk in tickers:
        try:
            chunks += ingest_filings(tk, max_filings=max_filings)
        except Exception as exc:
            errors.append(f"{tk}: {_short(str(exc), 60)}")
    if errors and len(errors) == len(tickers):
        return _FAILED, "; ".join(errors)
    detail = f"{chunks} chunks"
    if errors:
        detail += f" (failed: {'; '.join(errors)})"
    return _OK, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m alphadesk.pipelines.run_all",
        description="Ingest prices, macro indicators, and SEC filings for the given tickers.",
    )
    parser.add_argument("--tickers", nargs="+", required=True, metavar="TICKER",
                        help="ticker symbols, e.g. --tickers NVDA AAPL")
    parser.add_argument("--period", default="5y",
                        help="yfinance history period (default: 5y)")
    parser.add_argument("--skip-filings", action="store_true",
                        help="skip the SEC EDGAR filings step")
    parser.add_argument("--max-filings", type=int, default=2,
                        help="max filings per ticker to ingest (default: 2)")
    args = parser.parse_args(argv)

    tickers = list(dict.fromkeys(t.strip().upper() for t in args.tickers if t.strip()))
    if not tickers:
        parser.error("no valid tickers given")

    results: list[tuple[str, str, str]] = []

    print(f"[run_all] Step 1/3: prices for {', '.join(tickers)} (period {args.period})")
    try:
        rows = ingest_prices(tickers, period=args.period)
        results.append(("prices", _OK, f"{rows} rows"))
    except Exception as exc:
        results.append(("prices", _FAILED, _short(str(exc))))

    print("[run_all] Step 2/3: macro indicators")
    try:
        rows = ingest_macro(period=args.period)
        results.append(("macro", _OK, f"{rows} rows"))
    except Exception as exc:
        results.append(("macro", _FAILED, _short(str(exc))))

    if args.skip_filings:
        print("[run_all] Step 3/3: filings skipped (--skip-filings)")
        results.append(("filings", _SKIPPED, "--skip-filings"))
    else:
        print("[run_all] Step 3/3: SEC filings")
        status, detail = _run_filings(tickers, args.max_filings)
        results.append(("filings", status, detail))

    print()
    print("=" * 72)
    print("Pipeline summary")
    print("-" * 72)
    print(f"{'step':<10} {'status':<9} detail")
    print(f"{'-' * 10} {'-' * 9} {'-' * 40}")
    for step, status, detail in results:
        print(f"{step:<10} {status:<9} {detail}")
    print("=" * 72)

    executed = [r for r in results if r[1] != _SKIPPED]
    if executed and all(r[1] == _FAILED for r in executed):
        print("[run_all] Every step failed. If you are offline, seed demo data with: "
              "python -m alphadesk.sample_data --tickers " + " ".join(tickers))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
