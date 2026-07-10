"""Market data ingestion: yfinance daily OHLCV bars -> the prices table.

Downloads bars for one or more tickers, normalizes the several column layouts
yfinance can return (flat vs MultiIndex, with or without an "Adj Close"
column), and writes them idempotently through db.replace_range.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import yfinance as yf

from alphadesk import db

PRICE_COLUMNS = ["ticker", "trade_date", "open", "high", "low", "close", "adj_close", "volume"]


def frame_for_ticker(raw: Optional[pd.DataFrame], ticker: str, n_requested: int) -> Optional[pd.DataFrame]:
    """Extract one ticker's OHLCV sub-frame from a yfinance download result.

    Handles the three layouts yfinance produces across versions:
    MultiIndex with tickers on level 0 (group_by="ticker"), MultiIndex with
    tickers on level 1, and flat columns (single-ticker downloads).
    Returns None when the ticker is absent from the result.
    """
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in set(raw.columns.get_level_values(0)):
            return raw[ticker]
        if ticker in set(raw.columns.get_level_values(1)):
            return raw.xs(ticker, axis=1, level=1)
        return None
    return raw if n_requested == 1 else None


def _normalize(ticker: str, frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalize a raw yfinance frame to the exact prices-table layout.

    Output columns: ticker, trade_date (python date), open, high, low, close,
    adj_close, volume (int, NaN -> 0). Rows with a null close are dropped.
    Returns an empty frame when no usable data exists.
    """
    empty = pd.DataFrame(columns=PRICE_COLUMNS)
    if frame is None or frame.empty:
        return empty
    frame = frame.copy()
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    if "close" not in frame.columns:
        return empty
    if "adj_close" not in frame.columns:
        # Some yfinance versions auto-adjust by default and omit "Adj Close".
        frame["adj_close"] = frame["close"]
    for col in ("open", "high", "low"):
        if col not in frame.columns:
            frame[col] = frame["close"]
    if "volume" not in frame.columns:
        frame["volume"] = 0
    frame = frame.dropna(subset=["close"])
    if frame.empty:
        return empty
    idx = pd.to_datetime(frame.index)
    volume = pd.to_numeric(frame["volume"], errors="coerce").fillna(0)
    out = pd.DataFrame(
        {
            "ticker": ticker,
            "trade_date": [ts.date() for ts in idx],
            "open": pd.to_numeric(frame["open"], errors="coerce").astype(float).to_numpy(),
            "high": pd.to_numeric(frame["high"], errors="coerce").astype(float).to_numpy(),
            "low": pd.to_numeric(frame["low"], errors="coerce").astype(float).to_numpy(),
            "close": pd.to_numeric(frame["close"], errors="coerce").astype(float).to_numpy(),
            "adj_close": pd.to_numeric(frame["adj_close"], errors="coerce").astype(float).to_numpy(),
            "volume": [int(v) for v in volume],
        }
    )
    out = out.drop_duplicates(subset=["trade_date"], keep="last")
    return out[PRICE_COLUMNS]


def ingest_prices(tickers: list[str], period: str = "5y") -> int:
    """Download daily bars for `tickers` and upsert them into the prices table.

    Returns the total number of rows written. Tickers that return no data are
    skipped with a warning; a RuntimeError (naming the tickers) is raised only
    when every requested ticker fails.
    """
    wanted = list(dict.fromkeys(t.strip().upper() for t in tickers if t and t.strip()))
    if not wanted:
        return 0
    try:
        raw = yf.download(
            wanted,
            period=period,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"yfinance download failed for {', '.join(wanted)}: {exc}. "
            "Check network connectivity, or run alphadesk.sample_data for offline demo data."
        ) from exc

    total = 0
    failed: list[str] = []
    for tk in wanted:
        df = _normalize(tk, frame_for_ticker(raw, tk, len(wanted)))
        if df.empty:
            failed.append(tk)
            print(f"[market_data] WARNING: no price data returned for {tk} "
                  "(delisted symbol, typo, or network issue).")
            continue
        rows = db.replace_range(db.prices, df, "ticker")
        db.log_ingestion("market_data", tk, rows)
        total += rows
        print(f"[market_data] {tk}: wrote {rows} price rows "
              f"({df['trade_date'].min()} to {df['trade_date'].max()}).")

    if failed and len(failed) == len(wanted):
        raise RuntimeError(
            f"yfinance returned no data for {', '.join(failed)}. Verify the ticker "
            "symbols and network access, or run alphadesk.sample_data for offline demo data."
        )
    if failed:
        print(f"[market_data] Skipped tickers with no data: {', '.join(failed)}.")
    return total
