"""FastAPI backend for AlphaDesk.

Endpoints
    GET  /health            -- liveness plus provider / warehouse / vector stats
    GET  /tickers           -- tickers available in the price warehouse
    GET  /prices/{ticker}   -- OHLCV rows for charting (?days=365)
    POST /analyze           -- run the full agent desk, return InvestmentThesis
    GET  /analyze/stream    -- NDJSON stream of AgentEvent lines (?ticker=NVDA)

Run with:
    python -m alphadesk.api
or:
    uvicorn alphadesk.api:app --reload
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Iterator

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

import alphadesk
from alphadesk import db, llm, vectorstore
from alphadesk.config import get_settings
from alphadesk.schemas import AgentEvent, AnalyzeRequest, InvestmentThesis


def _clean_ticker(raw: str) -> str:
    """Validate a ticker with the shared AnalyzeRequest rules or raise 400."""
    try:
        return AnalyzeRequest(ticker=raw).ticker
    except ValidationError:
        raise HTTPException(status_code=400, detail=f"invalid ticker symbol: {raw!r}")


def _load_graph():
    """Import the agent graph lazily so /health works even if agents break."""
    try:
        from alphadesk.agents import graph
    except Exception as exc:  # pragma: no cover - import-time failure path
        raise HTTPException(
            status_code=500,
            detail=f"agent graph unavailable ({exc}); check that all dependencies are installed",
        )
    return graph


def _float_or_none(value: Any) -> float | None:
    """JSON-safe float: None stays None, NaN becomes None."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def create_app() -> FastAPI:
    """Build the AlphaDesk FastAPI application."""
    application = FastAPI(
        title="AlphaDesk API",
        version=alphadesk.__version__,
        description="Autonomous multi-agent hedge fund analyst desk. Research demo, not investment advice.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, Any]:
        """Liveness probe. Each stat is fetched independently so this endpoint
        never returns a 500; failed stats are null with a note in `errors`."""
        payload: dict[str, Any] = {
            "status": "ok",
            "llm_provider": None,
            "tickers": None,
            "vector_chunks": None,
        }
        errors: list[str] = []
        try:
            payload["llm_provider"] = llm.active_provider()
        except Exception as exc:
            errors.append(f"llm_provider: {exc}")
        try:
            payload["tickers"] = db.available_tickers()
        except Exception as exc:
            errors.append(f"tickers: {exc}")
        try:
            payload["vector_chunks"] = vectorstore.count()
        except Exception as exc:
            errors.append(f"vector_chunks: {exc}")
        if errors:
            payload["errors"] = errors
        return payload

    @application.get("/tickers")
    def tickers() -> dict[str, list[str]]:
        """Tickers present in the price warehouse."""
        try:
            return {"tickers": db.available_tickers()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"could not list tickers: {exc}")

    @application.get("/prices/{ticker}")
    def prices(ticker: str, days: int = Query(365, ge=1, le=20000)) -> dict[str, Any]:
        """OHLCV rows for the last `days` calendar days (relative to the most
        recent stored trade date), ordered by date ascending."""
        clean = _clean_ticker(ticker)
        try:
            db.ensure_tables()
            latest = db.run_sql(
                "SELECT MAX(trade_date) AS max_date FROM prices WHERE ticker = :ticker",
                {"ticker": clean},
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"price query failed: {exc}")

        max_raw = latest["max_date"].iloc[0] if not latest.empty else None
        if max_raw is None or pd.isna(max_raw):
            raise HTTPException(
                status_code=404,
                detail=f"no price data for {clean}; ingest it first "
                f"(python -m alphadesk.pipelines.run_all --tickers {clean})",
            )
        max_date: date = pd.to_datetime(max_raw).date()
        cutoff = max_date - timedelta(days=days)

        try:
            df = db.run_sql(
                "SELECT trade_date, open, high, low, close, volume FROM prices "
                "WHERE ticker = :ticker AND trade_date >= :cutoff "
                "ORDER BY trade_date ASC",
                {"ticker": clean, "cutoff": cutoff},
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"price query failed: {exc}")
        if df.empty:
            raise HTTPException(status_code=404, detail=f"no price rows for {clean} in the last {days} days")

        rows: list[dict[str, Any]] = []
        for record in df.to_dict(orient="records"):
            volume = _float_or_none(record.get("volume"))
            rows.append(
                {
                    "trade_date": pd.to_datetime(record["trade_date"]).date().isoformat(),
                    "open": _float_or_none(record.get("open")),
                    "high": _float_or_none(record.get("high")),
                    "low": _float_or_none(record.get("low")),
                    "close": _float_or_none(record.get("close")),
                    "volume": int(volume) if volume is not None else None,
                }
            )
        return {"ticker": clean, "rows": rows}

    @application.post("/analyze", response_model=InvestmentThesis)
    def analyze(request: AnalyzeRequest) -> InvestmentThesis:
        """Run the full analyst desk. Declared as a sync `def` endpoint so
        FastAPI executes the blocking graph run in its worker threadpool."""
        graph = _load_graph()
        try:
            return graph.run_analysis(request.ticker)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"analysis failed for {request.ticker}: {exc}")

    @application.get("/analyze/stream")
    def analyze_stream(ticker: str) -> StreamingResponse:
        """Stream one AgentEvent JSON object per line (NDJSON) while the desk
        works. On mid-stream failure the last line is a system warning event."""
        clean = _clean_ticker(ticker)
        graph = _load_graph()

        def event_lines() -> Iterator[str]:
            try:
                for event in graph.stream_analysis(clean):
                    yield event.model_dump_json() + "\n"
            except Exception as exc:
                fallback = AgentEvent(
                    agent="system",
                    type="warning",
                    content=f"analysis stream failed for {clean}: {exc}",
                )
                yield fallback.model_dump_json() + "\n"

        return StreamingResponse(event_lines(), media_type="application/x-ndjson")

    return application


app = create_app()


def main() -> None:
    """Entry point for `python -m alphadesk.api`."""
    settings = get_settings()
    url = f"http://{settings.api_host}:{settings.api_port}"
    print(f"AlphaDesk API starting at {url}")
    print(f"Interactive docs: {url}/docs")
    uvicorn.run("alphadesk.api:app", host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
