"""AlphaDesk weekly SEC filings DAG.

Runs every Saturday at 06:00 UTC: for each configured ticker, downloads the
latest 10-K/10-Q filings from SEC EDGAR, chunks them and stores embeddings
in the vector store.

Tickers come from the Airflow Variable "alphadesk_tickers" (comma-separated;
defaults to "NVDA,AAPL,MSFT"). Each ticker is a separate dynamically-mapped
task instance; a failure for one ticker (e.g. EDGAR throttling) is logged
and swallowed so the remaining tickers still run.

The `alphadesk` package is imported INSIDE the task functions so this DAG
file parses without the project dependencies installed.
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


@dag(
    dag_id="alphadesk_sec_filings",
    description="Weekly 10-K/10-Q ingestion into the vector store",
    schedule="0 6 * * 6",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    default_args=default_args,
    tags=["alphadesk"],
)
def sec_filings_dag():
    @task
    def list_tickers() -> list[str]:
        """Resolve the ticker list from the Airflow Variable at run time."""
        from airflow.models import Variable

        raw = Variable.get("alphadesk_tickers", default_var=DEFAULT_TICKERS)
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
        if not tickers:
            raise ValueError(
                "Airflow Variable 'alphadesk_tickers' resolved to an empty "
                "list; set it to e.g. 'NVDA,AAPL,MSFT'."
            )
        return tickers

    @task
    def ingest_ticker_filings(ticker: str) -> int:
        """Ingest filings for one ticker; never fail the whole run.

        Returns the number of chunks stored (0 when ingestion failed).
        """
        from alphadesk.pipelines.sec_filings import ingest_filings

        try:
            chunks = ingest_filings(ticker, max_filings=2)
            print(f"{ticker}: stored {chunks} filing chunks")
            return chunks
        except Exception as exc:  # continue past per-ticker failures
            print(
                f"{ticker}: filing ingestion FAILED and was skipped: {exc!r}. "
                "Check SEC_USER_AGENT (EDGAR requires a real contact) and "
                "network access, then re-run this task."
            )
            return 0

    ingest_ticker_filings.expand(ticker=list_tickers())


sec_filings_dag()
