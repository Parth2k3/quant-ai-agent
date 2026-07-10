"""Macro indicator ingestion: yfinance closes -> the macro_indicators table.

Six liquid proxies give the agents cross-asset context: equity volatility,
the 10-year yield, the dollar, oil, gold, and the S&P 500 itself.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from alphadesk import db
from alphadesk.pipelines.market_data import frame_for_ticker

MACRO_TICKERS: dict[str, str] = {
    "^VIX": "VIX",
    "^TNX": "US10Y",
    "DX-Y.NYB": "DXY",
    "CL=F": "WTI_OIL",
    "GC=F": "GOLD",
    "^GSPC": "SP500",
}


def _close_series(sub: pd.DataFrame | None) -> pd.Series | None:
    """Pull the close (or adjusted close) column from a per-symbol frame."""
    if sub is None or sub.empty:
        return None
    cols = {str(c).strip().lower().replace(" ", "_"): c for c in sub.columns}
    close_col = cols.get("close") or cols.get("adj_close")
    if close_col is None:
        return None
    series = pd.to_numeric(sub[close_col], errors="coerce").dropna()
    return series if not series.empty else None


def ingest_macro(period: str = "5y") -> int:
    """Download macro indicator closes and upsert them into macro_indicators.

    Returns the total number of rows written. Individual indicators that fail
    are skipped with a warning; a RuntimeError is raised only when every
    indicator fails (usually a network problem).
    """
    symbols = list(MACRO_TICKERS)
    try:
        raw = yf.download(
            symbols,
            period=period,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"yfinance macro download failed: {exc}. Check network connectivity, "
            "or run alphadesk.sample_data for offline demo data."
        ) from exc

    total = 0
    failed: list[str] = []
    for symbol, indicator in MACRO_TICKERS.items():
        series = _close_series(frame_for_ticker(raw, symbol, len(symbols)))
        if series is None:
            failed.append(indicator)
            print(f"[macro_data] WARNING: no data for {indicator} ({symbol}); skipping.")
            continue
        idx = pd.to_datetime(series.index)
        df = pd.DataFrame(
            {
                "indicator": indicator,
                "trade_date": [ts.date() for ts in idx],
                "value": series.astype(float).to_numpy(),
            }
        ).drop_duplicates(subset=["trade_date"], keep="last")
        rows = db.replace_range(db.macro_indicators, df, "indicator")
        db.log_ingestion("macro_data", indicator, rows)
        total += rows
        print(f"[macro_data] {indicator}: wrote {rows} rows.")

    if failed and len(failed) == len(MACRO_TICKERS):
        raise RuntimeError(
            "yfinance returned no data for any macro indicator "
            f"({', '.join(failed)}). Check network access, or run "
            "alphadesk.sample_data for offline demo data."
        )
    return total
