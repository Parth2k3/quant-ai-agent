"""Tests for the structured data layer (alphadesk.db)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from alphadesk import db
from alphadesk.db import UnsafeSQLError


def _price_frame() -> pd.DataFrame:
    """Five deterministic price rows for ticker TEST."""
    days = [date(2024, 1, d) for d in range(1, 6)]
    return pd.DataFrame(
        {
            "ticker": ["TEST"] * 5,
            "trade_date": days,
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "adj_close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [1_000_000, 1_100_000, 1_200_000, 1_300_000, 1_400_000],
        }
    )


def _count_prices(ticker: str) -> int:
    df = db.run_sql(
        "SELECT COUNT(*) AS n FROM prices WHERE ticker = :t", {"t": ticker}
    )
    return int(df["n"].iloc[0])


# --------------------------------------------------------------------------- #
# Table creation and idempotent ingestion                                      #
# --------------------------------------------------------------------------- #
def test_ensure_tables_is_idempotent() -> None:
    db.ensure_tables()
    db.ensure_tables()  # second call must not raise
    assert _count_prices("TEST") == 0


def test_replace_range_does_not_duplicate_on_reingest() -> None:
    frame = _price_frame()
    written_first = db.replace_range(db.prices, frame, entity_col="ticker")
    assert written_first == 5
    assert _count_prices("TEST") == 5

    # Re-ingesting the exact same date range must replace, not append.
    written_second = db.replace_range(db.prices, frame, entity_col="ticker")
    assert written_second == 5
    assert _count_prices("TEST") == 5


# --------------------------------------------------------------------------- #
# Read-only SQL guardrail                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select ticker, close from prices where ticker = 'TEST'",
        "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
        "with recent as (select * from prices) select count(*) from recent",
    ],
)
def test_validate_readonly_allows_selects(sql: str) -> None:
    cleaned = db.validate_readonly(sql)
    assert isinstance(cleaned, str)
    assert cleaned.lower().startswith(("select", "with"))


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO prices VALUES ('X', '2024-01-01', 1, 1, 1, 1, 1, 1)",
        "UPDATE prices SET close = 0",
        "DROP TABLE prices",
        "SELECT 1; DROP TABLE prices",   # multi-statement smuggling
        "CREATE TABLE evil (x INTEGER)",
        "DELETE FROM prices",
    ],
)
def test_validate_readonly_rejects_writes(sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        db.validate_readonly(sql)


def test_run_readonly_sql_returns_dataframe() -> None:
    db.ensure_tables()
    df = db.run_readonly_sql("SELECT 42 AS answer")
    assert isinstance(df, pd.DataFrame)
    assert int(df["answer"].iloc[0]) == 42


def test_run_readonly_sql_blocks_unsafe_statement() -> None:
    db.ensure_tables()
    with pytest.raises(UnsafeSQLError):
        db.run_readonly_sql("DROP TABLE prices")
    # Table must still exist and be queryable afterwards.
    assert _count_prices("TEST") == 0


# --------------------------------------------------------------------------- #
# Schema description for the text-to-SQL prompt                                #
# --------------------------------------------------------------------------- #
def test_describe_schema_mentions_both_tables() -> None:
    text = db.describe_schema()
    assert "prices" in text
    assert "macro_indicators" in text
