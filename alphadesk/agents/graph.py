"""LangGraph orchestration of the AlphaDesk analyst desk.

Topology::

    ensure_data -> (fundamental | quant | sentiment, in parallel)
                -> portfolio_manager -> validator
    validator --(problems and revisions < max_pm_revisions)--> portfolio_manager
    validator --(otherwise)--> END

Every node wraps its agent in try/except and substitutes an empty report with
a warning on failure, so the graph ALWAYS completes with a thesis (possibly a
low-confidence one carrying data-quality warnings).
"""
from __future__ import annotations

import operator
from functools import lru_cache
from typing import Annotated, Iterator, Optional, TypedDict

from langgraph.graph import END, StateGraph

from alphadesk import db, vectorstore
from alphadesk.agents.fundamental import run_fundamental
from alphadesk.agents.portfolio_manager import run_pm, validate_thesis
from alphadesk.agents.quant import run_quant
from alphadesk.agents.sentiment import run_sentiment
from alphadesk.config import get_settings
from alphadesk.schemas import (
    AgentEvent,
    AnalyzeRequest,
    FundamentalReport,
    InvestmentThesis,
    QuantReport,
    SentimentReport,
)


class DeskState(TypedDict, total=False):
    """Shared state flowing through the graph.

    ``data_notes`` and ``last_validation_problems`` are internal bookkeeping:
    ``data_notes`` carries ensure_data warnings (e.g. synthetic demo data)
    into ``thesis.data_quality_warnings``; ``last_validation_problems`` holds
    only the LATEST validator verdict for routing, while ``validation_notes``
    accumulates all feedback shown to the portfolio manager.
    """

    ticker: str
    events: Annotated[list[AgentEvent], operator.add]
    fundamental: FundamentalReport | None
    quant: QuantReport | None
    sentiment: SentimentReport | None
    thesis: InvestmentThesis | None
    validation_notes: Annotated[list[str], operator.add]
    revisions: int
    data_notes: Annotated[list[str], operator.add]
    last_validation_problems: list[str]


def _ev(agent: str, type_: str, content: str, payload: Optional[dict] = None) -> AgentEvent:
    return AgentEvent(agent=agent, type=type_, content=content, payload=payload)


# --------------------------------------------------------------------------- #
# Nodes                                                                         #
# --------------------------------------------------------------------------- #
def _have_prices(ticker: str) -> bool:
    try:
        return ticker in db.available_tickers()
    except Exception:
        return False


def _have_filings(ticker: str) -> bool:
    try:
        return vectorstore.count(ticker) > 0
    except Exception:
        return False


def _node_ensure_data(state: DeskState) -> DeskState:
    """Make sure price and filing data exist for the ticker, ingesting live
    data when possible and falling back to LOUDLY-flagged synthetic demo
    data when offline."""
    ticker = state["ticker"]
    events: list[AgentEvent] = [
        _ev("system", "status", f"checking data availability for {ticker}")
    ]
    data_notes: list[str] = []

    if not _have_prices(ticker):
        events.append(
            _ev("system", "status", f"no local price history for {ticker}; attempting live ingestion")
        )
        try:
            from alphadesk.pipelines.market_data import ingest_prices

            rows = ingest_prices([ticker])
            events.append(_ev("system", "status", f"ingested {rows} price rows for {ticker}"))
        except Exception as exc:
            events.append(_ev("system", "warning", f"live price ingestion failed: {exc}"))

    if not _have_filings(ticker):
        events.append(
            _ev("system", "status", f"no indexed filings for {ticker}; attempting SEC EDGAR ingestion")
        )
        try:
            from alphadesk.pipelines.sec_filings import ingest_filings

            chunks = ingest_filings(ticker, max_filings=1)
            events.append(
                _ev("system", "status", f"indexed {chunks} filing chunks for {ticker}")
            )
        except Exception as exc:
            events.append(_ev("system", "warning", f"SEC filing ingestion failed: {exc}"))

    if not _have_prices(ticker):
        # Offline fallback: seed fully synthetic demo data and say so loudly.
        try:
            from alphadesk.sample_data import seed

            seed([ticker])
            note = (
                f"SYNTHETIC DEMO DATA in use for {ticker}: live ingestion failed or was "
                "unavailable; all figures are illustrative only"
            )
            data_notes.append(note)
            events.append(_ev("system", "warning", "*** " + note + " ***"))
        except Exception as exc:
            note = (
                f"no market data available for {ticker}: live ingestion and synthetic "
                f"seeding both failed ({exc})"
            )
            data_notes.append(note)
            events.append(_ev("system", "warning", note))

    return {"events": events, "data_notes": data_notes}


def _node_fundamental(state: DeskState) -> DeskState:
    ticker = state["ticker"]
    try:
        report, events = run_fundamental(ticker)
    except Exception as exc:
        message = f"fundamental agent failed: {exc}"
        report = FundamentalReport(ticker=ticker, warnings=[message])
        events = [_ev("fundamental", "warning", message)]
    return {"fundamental": report, "events": events}


def _node_quant(state: DeskState) -> DeskState:
    ticker = state["ticker"]
    try:
        report, events = run_quant(ticker)
    except Exception as exc:
        message = f"quant agent failed: {exc}"
        report = QuantReport(ticker=ticker, warnings=[message])
        events = [_ev("quant", "warning", message)]
    return {"quant": report, "events": events}


def _node_sentiment(state: DeskState) -> DeskState:
    ticker = state["ticker"]
    try:
        report, events = run_sentiment(ticker)
    except Exception as exc:
        message = f"sentiment agent failed: {exc}"
        report = SentimentReport(ticker=ticker, warnings=[message])
        events = [_ev("sentiment", "warning", message)]
    return {"sentiment": report, "events": events}


def _reports_or_empty(
    state: DeskState, ticker: str
) -> tuple[FundamentalReport, QuantReport, SentimentReport]:
    fundamental = state.get("fundamental") or FundamentalReport(
        ticker=ticker, warnings=["fundamental report unavailable"]
    )
    quant = state.get("quant") or QuantReport(
        ticker=ticker, warnings=["quant report unavailable"]
    )
    sentiment = state.get("sentiment") or SentimentReport(
        ticker=ticker, warnings=["sentiment report unavailable"]
    )
    return fundamental, quant, sentiment


def _node_portfolio_manager(state: DeskState) -> DeskState:
    ticker = state["ticker"]
    fundamental, quant, sentiment = _reports_or_empty(state, ticker)
    notes = list(state.get("validation_notes") or []) or None
    revisions = state.get("revisions", 0)
    if state.get("last_validation_problems"):
        revisions += 1  # this run is a revision requested by the validator
    try:
        thesis, events = run_pm(ticker, fundamental, quant, sentiment, notes)
    except Exception as exc:
        message = f"portfolio manager failed: {exc}"
        thesis = InvestmentThesis(
            ticker_symbol=ticker,
            quantitative_metrics=quant.metrics,
            risk_factors=fundamental.risk_factors,
            news_sentiment_score=sentiment.score,
            news_sentiment_label=sentiment.label,
            fundamental_summary=fundamental.summary,
            final_recommendation="HOLD",
            confidence=0.05,
            rationale=message,
            data_quality_warnings=(
                list(fundamental.warnings)
                + list(quant.warnings)
                + list(sentiment.warnings)
                + [message]
            ),
        )
        events = [_ev("portfolio_manager", "warning", message)]
    for note in state.get("data_notes") or []:
        if note not in thesis.data_quality_warnings:
            thesis.data_quality_warnings.append(note)
    return {"thesis": thesis, "events": events, "revisions": revisions}


def _node_validator(state: DeskState) -> DeskState:
    ticker = state["ticker"]
    thesis = state.get("thesis")
    events: list[AgentEvent] = [_ev("system", "status", "validating thesis")]
    if thesis is None:
        events.append(_ev("system", "warning", "no thesis produced; nothing to validate"))
        return {"events": events, "last_validation_problems": [], "validation_notes": []}
    fundamental, quant, sentiment = _reports_or_empty(state, ticker)
    try:
        problems = validate_thesis(thesis, fundamental, quant, sentiment)
    except Exception as exc:
        problems = []
        events.append(_ev("system", "warning", f"validator error (skipping checks): {exc}"))
    if problems:
        events.append(
            _ev(
                "system",
                "warning",
                f"validation found {len(problems)} problem(s): " + "; ".join(problems),
                {"problems": problems},
            )
        )
    else:
        events.append(_ev("system", "status", "thesis validated: all checks passed"))
    return {
        "events": events,
        "validation_notes": problems,
        "last_validation_problems": problems,
    }


def _route_after_validator(state: DeskState) -> str:
    problems = state.get("last_validation_problems") or []
    if problems and state.get("revisions", 0) < get_settings().max_pm_revisions:
        return "revise"
    return "done"


# --------------------------------------------------------------------------- #
# Graph construction and public entry points                                    #
# --------------------------------------------------------------------------- #
def build_graph():
    """Build and compile the analyst-desk graph."""
    graph = StateGraph(DeskState)
    graph.add_node("ensure_data", _node_ensure_data)
    graph.add_node("fundamental_analyst", _node_fundamental)
    graph.add_node("quant_analyst", _node_quant)
    graph.add_node("sentiment_analyst", _node_sentiment)
    graph.add_node("portfolio_manager", _node_portfolio_manager)
    graph.add_node("validator", _node_validator)

    graph.set_entry_point("ensure_data")
    for analyst in ("fundamental_analyst", "quant_analyst", "sentiment_analyst"):
        graph.add_edge("ensure_data", analyst)
    graph.add_edge(
        ["fundamental_analyst", "quant_analyst", "sentiment_analyst"], "portfolio_manager"
    )
    graph.add_edge("portfolio_manager", "validator")
    graph.add_conditional_edges(
        "validator",
        _route_after_validator,
        {"revise": "portfolio_manager", "done": END},
    )
    return graph.compile()


@lru_cache(maxsize=1)
def _compiled_graph():
    return build_graph()


def run_analysis(ticker: str) -> InvestmentThesis:
    """Run the full desk for *ticker* and return the validated thesis.

    Raises ``ValueError`` for an invalid ticker and ``RuntimeError`` if the
    graph somehow completes without producing a thesis.
    """
    clean = AnalyzeRequest(ticker=ticker).ticker
    final_state = _compiled_graph().invoke({"ticker": clean, "revisions": 0})
    thesis = final_state.get("thesis")
    if thesis is None:
        raise RuntimeError(f"analysis for {clean} completed without producing a thesis")
    return thesis


def stream_analysis(ticker: str) -> Iterator[AgentEvent]:
    """Stream every AgentEvent produced by the desk, in order.

    The final event has ``type='final'`` and carries the thesis as
    ``payload=thesis.model_dump(mode='json')``.
    """
    clean = AnalyzeRequest(ticker=ticker).ticker
    thesis: Optional[InvestmentThesis] = None
    for update in _compiled_graph().stream(
        {"ticker": clean, "revisions": 0}, stream_mode="updates"
    ):
        if not isinstance(update, dict):
            continue
        for node_update in update.values():
            if not isinstance(node_update, dict):
                continue
            for event in node_update.get("events") or []:
                if isinstance(event, AgentEvent):
                    yield event
            node_thesis = node_update.get("thesis")
            if isinstance(node_thesis, InvestmentThesis):
                thesis = node_thesis
    if thesis is None:
        raise RuntimeError(f"analysis stream for {clean} ended without a thesis")
    yield AgentEvent(
        agent="portfolio_manager",
        type="final",
        content="analysis complete",
        payload=thesis.model_dump(mode="json"),
    )
