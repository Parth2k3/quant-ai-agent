"""Tests for the offline synthetic demo data (alphadesk.sample_data)."""
from __future__ import annotations

import pytest

from alphadesk import db, sample_data, vectorstore


def _last_close(ticker: str) -> float:
    df = db.run_sql(
        "SELECT close FROM prices WHERE ticker = :t "
        "ORDER BY trade_date DESC LIMIT 1",
        {"t": ticker},
    )
    assert not df.empty, f"no price rows found for {ticker}"
    return float(df["close"].iloc[0])


def test_seed_writes_prices_macro_and_chunks() -> None:
    sample_data.seed(["TEST"], days=400)

    n_prices = int(
        db.run_sql(
            "SELECT COUNT(*) AS n FROM prices WHERE ticker = 'TEST'"
        )["n"].iloc[0]
    )
    assert n_prices > 100, "seed should write a substantial price history"

    n_macro = int(
        db.run_sql("SELECT COUNT(*) AS n FROM macro_indicators")["n"].iloc[0]
    )
    assert n_macro > 0, "seed should write macro indicator rows"

    assert vectorstore.count("TEST") > 0, "seed should store synthetic filing chunks"


def test_seed_is_deterministic() -> None:
    sample_data.seed(["TEST"], days=400)
    first = _last_close("TEST")

    sample_data.seed(["TEST"], days=400)
    second = _last_close("TEST")

    assert second == pytest.approx(first, rel=1e-9)
