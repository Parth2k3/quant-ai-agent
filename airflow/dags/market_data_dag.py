"""AlphaDesk daily market-data DAG.

Runs every weekday at 22:00 UTC (after US market close): ingests OHLCV
prices for the configured ticker list, then refreshes macro indicators.

The ticker list comes from the Airflow Variable "alphadesk_tickers"
(comma-separated, e.g. "NVDA,AAPL,MSFT"). If the Variable is not set the
default list is used.

The `alphadesk` package is imported INSIDE the task functions so this DAG
file parses even on schedulers where the project dependencies are not yet
installed (parse-time imports must stay light).
"""
from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.decorators import dag, task

DEFAULT_TICKERS = "NVDA,AAPL,MSFT"

default_args = {
    "owner": "alphadesk",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def _ticker_list() -> list[str]:
    """Resolve the ticker list from the Airflow Variable at RUN time."""
    from airflow.models import Variable

    raw = Variable.get("alphadesk_tickers", default_var=DEFAULT_TICKERS)
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    if not tickers:
        raise ValueError(
            "Airflow Variable 'alphadesk_tickers' resolved to an empty list; "
            "set it to a comma-separated string such as 'NVDA,AAPL,MSFT'."
        )
    return tickers


@dag(
    dag_id="alphadesk_market_data",
    description="Daily OHLCV price and macro indicator ingestion",
    schedule="0 22 * * 1-5",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    default_args=default_args,
    tags=["alphadesk"],
)
def market_data_dag():
    @task
    def ingest_prices() -> int:
        """Ingest daily OHLCV prices for every configured ticker."""
        from alphadesk.pipelines.market_data import ingest_prices as run

        tickers = _ticker_list()
        rows = run(tickers, period="5y")
        print(f"ingest_prices wrote {rows} rows for {','.join(tickers)}")
        return rows

    @task
    def ingest_macro() -> int:
        """Ingest macro indicators (VIX, US10Y, DXY, WTI_OIL, GOLD, SP500)."""
        from alphadesk.pipelines.macro_data import ingest_macro as run

        rows = run(period="5y")
        print(f"ingest_macro wrote {rows} rows")
        return rows

    ingest_prices() >> ingest_macro()


market_data_dag()
