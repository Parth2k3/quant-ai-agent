"""Agent 2: Quantitative analyst (text-to-SQL over the price warehouse).

In LLM mode the model writes one SELECT per metric against the schema from
``db.describe_schema()``; execution errors are fed back for up to
``settings.sql_max_retries`` repair attempts, then the metric falls back to
its canned SQL. In mock mode the canned SQL runs directly. Either way the
executed SQL is recorded in the report and emitted in events so the
dashboard can show the agent writing SQL.

All canned statements are portable across DuckDB and PostgreSQL. RSI(14) and
the 1-year max drawdown fetch rows via SQL and finish in pandas.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable, Optional

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from alphadesk import db
from alphadesk.agents.llm_utils import message_text
from alphadesk.config import get_settings
from alphadesk.llm import get_chat_model
from alphadesk.schemas import AgentEvent, QuantMetrics, QuantReport

# Same character policy as AnalyzeRequest: upper-case alphanumerics plus .-^
_TICKER_RE = re.compile(r"^[A-Z0-9.\-^]{1,10}$")
_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

CANNED_SQL: dict[str, str] = {
    "latest_close": (
        "SELECT close AS last_close, trade_date AS as_of FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 1"
    ),
    "ma_50": (
        "SELECT AVG(close) AS ma_50 FROM (SELECT close FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 50) recent"
    ),
    "ma_200": (
        "SELECT AVG(close) AS ma_200 FROM (SELECT close FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 200) recent"
    ),
    "annualized_volatility": (
        "SELECT STDDEV(log_ret) * SQRT(252) AS annualized_volatility FROM ("
        "SELECT LN(close / LAG(close) OVER (ORDER BY trade_date)) AS log_ret "
        "FROM (SELECT trade_date, close FROM prices WHERE ticker = '{ticker}' "
        "ORDER BY trade_date DESC LIMIT 253) recent) rets WHERE log_ret IS NOT NULL"
    ),
    "rsi_14": (
        "SELECT trade_date, close FROM prices WHERE ticker = '{ticker}' "
        "ORDER BY trade_date DESC LIMIT 60"
    ),
    "max_drawdown_1y": (
        "SELECT trade_date, close FROM prices WHERE ticker = '{ticker}' "
        "ORDER BY trade_date DESC LIMIT 252"
    ),
    "return_1m": (
        "SELECT (SELECT close FROM prices WHERE ticker = '{ticker}' "
        "ORDER BY trade_date DESC LIMIT 1) / NULLIF((SELECT close FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 1 OFFSET 21), 0) "
        "- 1 AS return_1m"
    ),
    "return_3m": (
        "SELECT (SELECT close FROM prices WHERE ticker = '{ticker}' "
        "ORDER BY trade_date DESC LIMIT 1) / NULLIF((SELECT close FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 1 OFFSET 63), 0) "
        "- 1 AS return_3m"
    ),
    "return_1y": (
        "SELECT (SELECT close FROM prices WHERE ticker = '{ticker}' "
        "ORDER BY trade_date DESC LIMIT 1) / NULLIF((SELECT close FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 1 OFFSET 252), 0) "
        "- 1 AS return_1y"
    ),
    "avg_volume_30d": (
        "SELECT AVG(volume) AS avg_volume_30d FROM (SELECT volume FROM prices "
        "WHERE ticker = '{ticker}' ORDER BY trade_date DESC LIMIT 30) recent"
    ),
}

_ROUNDING: dict[str, int] = {
    "last_close": 4,
    "ma_50": 4,
    "ma_200": 4,
    "annualized_volatility": 4,
    "rsi_14": 2,
    "max_drawdown_1y": 4,
    "return_1m": 4,
    "return_3m": 4,
    "return_1y": 4,
    "avg_volume_30d": 0,
}


def _event(type_: str, content: str, payload: Optional[dict] = None) -> AgentEvent:
    return AgentEvent(agent="quant", type=type_, content=content, payload=payload)


def _validate_ticker(ticker: str) -> str:
    """Validate the ticker with the same policy as AnalyzeRequest so it is
    safe to interpolate into SQL string literals."""
    cleaned = ticker.strip().upper()
    if not _TICKER_RE.match(cleaned):
        raise ValueError(f"invalid ticker symbol: {ticker!r}")
    return cleaned


# --------------------------------------------------------------------------- #
# Result finishers (tolerant of both canned and LLM-written column names)      #
# --------------------------------------------------------------------------- #
def _coerce_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _first_scalar(df: pd.DataFrame) -> Optional[float]:
    if df is None or df.empty:
        return None
    for value in df.iloc[0]:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(number) and not math.isinf(number):
            return number
    return None


def _scalar_field(field: str) -> Callable[[pd.DataFrame], Optional[dict[str, Any]]]:
    def finish(df: pd.DataFrame) -> Optional[dict[str, Any]]:
        value = _first_scalar(df)
        return None if value is None else {field: value}

    return finish


def _finish_latest_close(df: pd.DataFrame) -> Optional[dict[str, Any]]:
    if df is None or df.empty:
        return None
    close: Optional[float] = None
    as_of: Optional[date] = None
    for value in df.iloc[0]:
        if value is None:
            continue
        coerced = _coerce_date(value)
        if coerced is not None and as_of is None:
            as_of = coerced
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if close is None and not math.isnan(number):
            close = number
    if close is None:
        return None
    result: dict[str, Any] = {"last_close": close}
    if as_of is not None:
        result["as_of"] = as_of
    return result


def _close_series(df: pd.DataFrame) -> Optional[pd.Series]:
    """Chronologically ascending close series from a (trade_date, close)
    style result. Sorts by any date-like column; otherwise assumes the
    canned newest-first ordering and reverses."""
    if df is None or df.empty:
        return None
    lowered = {str(c).lower(): c for c in df.columns}
    close_col = next((lowered[k] for k in lowered if "close" in k), None)
    date_col = next((lowered[k] for k in lowered if "date" in k), None)
    if close_col is None:
        numeric = df.select_dtypes("number").columns
        if len(numeric) == 0:
            return None
        close_col = numeric[0]
    work = df.sort_values(date_col) if date_col is not None else df.iloc[::-1]
    series = pd.to_numeric(work[close_col], errors="coerce").dropna().reset_index(drop=True)
    return series if not series.empty else None


def _finish_rsi(df: pd.DataFrame) -> Optional[dict[str, Any]]:
    closes = _close_series(df)
    if closes is None or len(closes) < 15:
        return None
    delta = closes.diff().dropna()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.rolling(14).mean().iloc[-1]
    avg_loss = losses.rolling(14).mean().iloc[-1]
    if pd.isna(avg_gain) or pd.isna(avg_loss):
        return None
    rsi = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return {"rsi_14": float(min(100.0, max(0.0, rsi)))}


def _finish_drawdown(df: pd.DataFrame) -> Optional[dict[str, Any]]:
    closes = _close_series(df)
    if closes is None or len(closes) < 2:
        return None
    drawdown = closes / closes.cummax() - 1.0
    value = float(drawdown.min())
    if math.isnan(value):
        return None
    return {"max_drawdown_1y": min(value, 0.0)}


@dataclass(frozen=True)
class _MetricSpec:
    name: str
    description: str
    finish: Callable[[pd.DataFrame], Optional[dict[str, Any]]]


_METRIC_SPECS: list[_MetricSpec] = [
    _MetricSpec(
        "latest_close",
        "the most recent close and its trade_date for the ticker "
        "(two columns: last_close, as_of).",
        _finish_latest_close,
    ),
    _MetricSpec(
        "ma_50",
        "50-day simple moving average: AVG(close) over the most recent 50 rows "
        "for the ticker. Return a single numeric value.",
        _scalar_field("ma_50"),
    ),
    _MetricSpec(
        "ma_200",
        "200-day simple moving average: AVG(close) over the most recent 200 rows "
        "for the ticker. Return a single numeric value.",
        _scalar_field("ma_200"),
    ),
    _MetricSpec(
        "annualized_volatility",
        "standard deviation of daily log returns LN(close / previous close) over "
        "the most recent ~252 trading days, multiplied by SQRT(252). "
        "Return a single numeric value.",
        _scalar_field("annualized_volatility"),
    ),
    _MetricSpec(
        "rsi_14",
        "return the most recent 60 rows of (trade_date, close) for the ticker, "
        "newest first; RSI(14) is computed downstream from those closes.",
        _finish_rsi,
    ),
    _MetricSpec(
        "max_drawdown_1y",
        "return the most recent 252 rows of (trade_date, close) for the ticker; "
        "the maximum peak-to-trough drawdown is computed downstream.",
        _finish_drawdown,
    ),
    _MetricSpec(
        "return_1m",
        "simple return over ~21 trading days: latest close divided by the close "
        "21 rows earlier, minus 1. Return a single numeric value.",
        _scalar_field("return_1m"),
    ),
    _MetricSpec(
        "return_3m",
        "simple return over ~63 trading days: latest close divided by the close "
        "63 rows earlier, minus 1. Return a single numeric value.",
        _scalar_field("return_3m"),
    ),
    _MetricSpec(
        "return_1y",
        "simple return over ~252 trading days: latest close divided by the close "
        "252 rows earlier, minus 1. Return a single numeric value.",
        _scalar_field("return_1y"),
    ),
    _MetricSpec(
        "avg_volume_30d",
        "average traded volume over the most recent 30 rows for the ticker. "
        "Return a single numeric value.",
        _scalar_field("avg_volume_30d"),
    ),
]


def _extract_sql(text: str) -> str:
    match = _SQL_FENCE_RE.search(text)
    if match:
        text = match.group(1)
    text = text.strip()
    if text.lower().startswith("sql:"):
        text = text[4:]
    return text.strip().rstrip(";").strip()


def _run_canned(
    ticker: str,
    spec: _MetricSpec,
    events: list[AgentEvent],
    sql_log: list[str],
) -> Optional[dict[str, Any]]:
    sql = CANNED_SQL[spec.name].format(ticker=ticker)
    events.append(_event("tool_call", sql, {"metric": spec.name, "source": "canned"}))
    try:
        df = db.run_readonly_sql(sql)
    except Exception as exc:
        events.append(_event("warning", f"{spec.name}: canned SQL failed: {exc}"))
        return None
    sql_log.append(sql)
    result = spec.finish(df)
    summary = ", ".join(f"{k}={v}" for k, v in result.items()) if result else "no value"
    events.append(_event("tool_result", f"{spec.name}: {summary}", {"metric": spec.name}))
    return result


def _run_llm_metric(
    model: Any,
    ticker: str,
    spec: _MetricSpec,
    events: list[AgentEvent],
    sql_log: list[str],
) -> Optional[dict[str, Any]]:
    """Text-to-SQL loop for one metric. Returns None if every attempt fails
    so the caller falls back to the canned SQL."""
    settings = get_settings()
    system = (
        "You are a quantitative analyst who writes SQL.\n"
        + db.describe_schema()
        + "\nRules: reply with exactly ONE SELECT statement and nothing else. "
        "No DDL or DML, no comments, no markdown fences. The query must run "
        "unchanged on both DuckDB and PostgreSQL."
    )
    base_user = (
        f"Write one SELECT for ticker '{ticker}' (filter WHERE ticker = '{ticker}').\n"
        f"Metric: {spec.name}. Definition: {spec.description}"
    )
    prompt = base_user
    attempts = 1 + max(0, settings.sql_max_retries)
    for attempt in range(1, attempts + 1):
        try:
            raw = message_text(
                model.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
            )
        except Exception as exc:
            events.append(
                _event("warning", f"{spec.name}: LLM unavailable ({exc}); using canned SQL")
            )
            return None
        sql = _extract_sql(raw)
        if not sql:
            prompt = base_user + "\nYour previous reply contained no SQL. Return only one SELECT."
            continue
        if ticker not in sql.upper():
            prompt = (
                base_user
                + f"\nYour previous SQL did not filter on the ticker. It must include "
                f"WHERE ticker = '{ticker}'. Return only the corrected SELECT."
            )
            continue
        events.append(
            _event("tool_call", sql, {"metric": spec.name, "source": "llm", "attempt": attempt})
        )
        try:
            df = db.run_readonly_sql(sql)
        except Exception as exc:
            events.append(_event("tool_result", f"{spec.name}: SQL failed: {exc}"))
            prompt = (
                base_user
                + f"\nYour previous SQL failed with this error:\n{exc}\n"
                f"The SQL was:\n{sql}\nReturn only the corrected SELECT."
            )
            continue
        sql_log.append(sql)
        result = spec.finish(df)
        if result is not None:
            summary = ", ".join(f"{k}={v}" for k, v in result.items())
            events.append(_event("tool_result", f"{spec.name}: {summary}", {"metric": spec.name}))
            return result
        events.append(_event("tool_result", f"{spec.name}: query returned no usable value"))
        prompt = (
            base_user
            + "\nYour previous SQL executed but returned no usable value. "
            "Return only the corrected SELECT."
        )
    events.append(
        _event("warning", f"text-to-SQL failed for {spec.name}; falling back to canned SQL")
    )
    return None


def _build_commentary(ticker: str, m: QuantMetrics) -> str:
    """Deterministic commentary: trend, momentum, RSI zone, volatility regime.

    Volatility regime: annualized vol < 0.25 low, 0.25-0.45 moderate,
    > 0.45 high.
    """
    parts: list[str] = []
    if m.last_close is not None and m.ma_50 is not None and m.ma_200 is not None:
        if m.last_close > m.ma_50 > m.ma_200:
            parts.append(
                f"{ticker} is in an uptrend: the last close {m.last_close:.2f} sits above "
                f"the 50-day average {m.ma_50:.2f}, which is above the 200-day average "
                f"{m.ma_200:.2f}."
            )
        elif m.last_close < m.ma_50 < m.ma_200:
            parts.append(
                f"{ticker} is in a downtrend: the last close {m.last_close:.2f} sits below "
                f"the 50-day average {m.ma_50:.2f}, which is below the 200-day average "
                f"{m.ma_200:.2f}."
            )
        else:
            parts.append(
                f"{ticker} shows a mixed trend: last close {m.last_close:.2f} versus a "
                f"50-day average of {m.ma_50:.2f} and a 200-day average of {m.ma_200:.2f}."
            )
    elif m.last_close is not None:
        parts.append(
            f"Last close for {ticker} is {m.last_close:.2f}; moving averages are unavailable."
        )
    if m.return_3m is not None:
        direction = "gained" if m.return_3m >= 0 else "lost"
        momentum = f"Over the past three months the stock has {direction} {abs(m.return_3m) * 100:.1f}%"
        if m.return_1y is not None:
            momentum += f" ({m.return_1y * 100:+.1f}% over one year)"
        parts.append(momentum + ".")
    if m.rsi_14 is not None:
        if m.rsi_14 > 70:
            zone = "in overbought territory"
        elif m.rsi_14 < 30:
            zone = "in oversold territory"
        else:
            zone = "in neutral territory"
        parts.append(f"RSI(14) at {m.rsi_14:.1f} is {zone}.")
    if m.annualized_volatility is not None:
        if m.annualized_volatility < 0.25:
            regime = "low"
        elif m.annualized_volatility <= 0.45:
            regime = "moderate"
        else:
            regime = "high"
        parts.append(
            f"Annualized volatility of {m.annualized_volatility:.2f} indicates a {regime} "
            "volatility regime."
        )
    if m.max_drawdown_1y is not None:
        parts.append(
            f"The maximum drawdown over the past year was {m.max_drawdown_1y * 100:.1f}%."
        )
    return " ".join(parts) or f"Insufficient price data to characterize {ticker}."


def run_quant(ticker: str) -> tuple[QuantReport, list[AgentEvent]]:
    """Run the quantitative analysis for *ticker*.

    Returns the report plus the agent events emitted along the way. Never
    raises for data problems: warnings are recorded on the report instead.
    """
    events: list[AgentEvent] = []
    try:
        ticker = _validate_ticker(ticker)
    except ValueError as exc:
        events.append(_event("warning", str(exc)))
        return QuantReport(ticker=str(ticker).strip().upper()[:16], warnings=[str(exc)]), events

    events.append(_event("status", f"starting quantitative analysis for {ticker}"))
    try:
        db.ensure_tables()
    except Exception as exc:
        warning = f"price database unavailable: {exc}"
        events.append(_event("warning", warning))
        return QuantReport(ticker=ticker, warnings=[warning]), events

    sql_log: list[str] = []
    warnings: list[str] = []
    fields: dict[str, Any] = {}
    missing: list[str] = []

    # Availability probe doubles as the latest_close metric (always canned so
    # the "no price history" case is detected deterministically).
    latest_spec = _METRIC_SPECS[0]
    latest = _run_canned(ticker, latest_spec, events, sql_log)
    if latest is None:
        warning = f"no price history for {ticker}"
        warnings.append(warning)
        events.append(_event("warning", warning))
        return (
            QuantReport(ticker=ticker, sql_queries=sql_log, commentary="", warnings=warnings),
            events,
        )
    fields.update(latest)

    model = get_chat_model()
    for spec in _METRIC_SPECS[1:]:
        result: Optional[dict[str, Any]] = None
        if model is not None:
            result = _run_llm_metric(model, ticker, spec, events, sql_log)
        if result is None:
            result = _run_canned(ticker, spec, events, sql_log)
        if result:
            fields.update(result)
        else:
            missing.append(spec.name)

    if missing:
        warnings.append("insufficient data for: " + ", ".join(missing))

    for key, digits in _ROUNDING.items():
        value = fields.get(key)
        if isinstance(value, float):
            fields[key] = round(value, digits)
    if "rsi_14" in fields and fields["rsi_14"] is not None:
        fields["rsi_14"] = min(100.0, max(0.0, float(fields["rsi_14"])))

    metrics = QuantMetrics(**fields)
    commentary = _build_commentary(ticker, metrics)
    events.append(_event("message", commentary))
    report = QuantReport(
        ticker=ticker,
        metrics=metrics,
        sql_queries=sql_log,
        commentary=commentary,
        warnings=warnings,
    )
    return report, events
