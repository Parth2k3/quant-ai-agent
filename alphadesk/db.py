"""Structured (quant) data layer.

DuckDB by default (single local file, superb analytical SQL); switch to
PostgreSQL by setting DATABASE_URL. All access goes through SQLAlchemy so the
same code serves both engines.

The Quantitative Analyst agent executes model-generated SQL through
`run_readonly_sql`, which enforces a single-SELECT allowlist as a guardrail.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import (
    BigInteger,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    Sequence,
    String,
    Table,
)

from .config import get_settings

metadata = MetaData()

prices = Table(
    "prices",
    metadata,
    Column("ticker", String(16), primary_key=True),
    Column("trade_date", Date, primary_key=True),
    Column("open", Float),
    Column("high", Float),
    Column("low", Float),
    Column("close", Float),
    Column("adj_close", Float),
    Column("volume", BigInteger),
)

macro_indicators = Table(
    "macro_indicators",
    metadata,
    Column("indicator", String(32), primary_key=True),
    Column("trade_date", Date, primary_key=True),
    Column("value", Float),
)

ingestion_log = Table(
    "ingestion_log",
    metadata,
    # Explicit Sequence: portable autoincrement (DuckDB has no SERIAL type).
    Column("id", Integer, Sequence("ingestion_log_id_seq"), primary_key=True),
    Column("pipeline", String(64)),
    Column("entity", String(32)),
    Column("rows", Integer),
    Column("ran_at", DateTime),
)

_engine: sa.Engine | None = None


def get_engine() -> sa.Engine:
    global _engine
    if _engine is None:
        _engine = sa.create_engine(get_settings().database_url)
    return _engine


def reset_engine() -> None:
    """Dispose the cached engine (used by tests and after config changes)."""
    global _engine
    if _engine is not None:
        _engine.dispose()
    _engine = None


def ensure_tables() -> None:
    metadata.create_all(get_engine())


def replace_range(table: Table, df: pd.DataFrame, entity_col: str, date_col: str = "trade_date") -> int:
    """Idempotent upsert: for each entity in df, delete its rows within the
    incoming date range, then insert. Portable across DuckDB and PostgreSQL."""
    if df.empty:
        return 0
    ensure_tables()
    records = df.to_dict(orient="records")
    with get_engine().begin() as conn:
        for entity, group in df.groupby(entity_col):
            lo, hi = group[date_col].min(), group[date_col].max()
            conn.execute(
                table.delete().where(
                    table.c[entity_col] == entity,
                    table.c[date_col] >= lo,
                    table.c[date_col] <= hi,
                )
            )
        conn.execute(table.insert(), records)
    return len(records)


def log_ingestion(pipeline: str, entity: str, rows: int) -> None:
    ensure_tables()
    with get_engine().begin() as conn:
        conn.execute(
            ingestion_log.insert().values(
                pipeline=pipeline, entity=entity, rows=rows,
                ran_at=datetime.now(timezone.utc).replace(tzinfo=None),
            )
        )


# --------------------------------------------------------------------------- #
# Read-only SQL execution for the Quant agent                                  #
# --------------------------------------------------------------------------- #
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|export|import|"
    r"pragma|install|load|call|grant|revoke|truncate|vacuum|set)\b",
    re.IGNORECASE,
)


class UnsafeSQLError(ValueError):
    pass


def _strip_literals(sql: str) -> str:
    return re.sub(r"'([^']|'')*'", "''", sql)


def validate_readonly(sql: str) -> str:
    stripped = sql.strip().rstrip(";").strip()
    if ";" in stripped:
        raise UnsafeSQLError("multiple statements are not allowed")
    if not re.match(r"^(select|with)\b", stripped, re.IGNORECASE):
        raise UnsafeSQLError("only SELECT queries are allowed")
    if _FORBIDDEN.search(_strip_literals(stripped)):
        raise UnsafeSQLError("statement contains a forbidden keyword")
    return stripped


def run_readonly_sql(sql: str) -> pd.DataFrame:
    """Validate then execute a single SELECT and return a DataFrame."""
    safe = validate_readonly(sql)
    with get_engine().connect() as conn:
        return pd.read_sql_query(sa.text(safe), conn)


def run_sql(sql: str, params: dict | None = None) -> pd.DataFrame:
    """Trusted internal queries (no allowlist)."""
    with get_engine().connect() as conn:
        return pd.read_sql_query(sa.text(sql), conn, params=params)


def describe_schema() -> str:
    """Human/LLM-readable schema description used in the text-to-SQL prompt."""
    lines = []
    for table in (prices, macro_indicators):
        cols = ", ".join(f"{c.name} {c.type}" for c in table.columns)
        lines.append(f"TABLE {table.name} ({cols})")
    lines.append(
        "Notes: prices has one row per (ticker, trade_date); tickers are upper-case. "
        "macro_indicators holds one row per (indicator, trade_date); indicators include "
        "VIX, US10Y, DXY, WTI_OIL, GOLD, SP500."
    )
    return "\n".join(lines)


def available_tickers() -> list[str]:
    ensure_tables()
    df = run_sql("SELECT DISTINCT ticker FROM prices ORDER BY ticker")
    return df["ticker"].tolist()
