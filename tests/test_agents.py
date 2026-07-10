"""Tests for the individual analyst agents in mock (no-LLM) mode.

News fetching is monkeypatched with canned headlines so the Sentiment
Analyst runs fully offline. The patch is applied both on
alphadesk.agents.tools and, if the sentiment module imported the function
by name, on alphadesk.agents.sentiment.
"""
from __future__ import annotations

import inspect

import pytest

from alphadesk.agents import portfolio_manager
from alphadesk.agents.fundamental import run_fundamental
from alphadesk.agents.quant import run_quant
from alphadesk.agents.sentiment import run_sentiment
from alphadesk.schemas import (
    Citation,
    FundamentalReport,
    InvestmentThesis,
    QuantReport,
    RiskFactor,
    SentimentReport,
)

CANNED_NEWS = [
    # Three clearly positive headlines for VADER.
    {
        "title": "TEST soars to record high after outstanding earnings beat",
        "publisher": "UnitTest Wire",
        "link": "https://example.com/1",
        "published": None,
        "summary": "Great results and excellent growth delight investors.",
    },
    {
        "title": "Analysts praise TEST for brilliant growth and superb outlook",
        "publisher": "UnitTest Wire",
        "link": "https://example.com/2",
        "published": None,
        "summary": "Impressive momentum and strong demand ahead.",
    },
    {
        "title": "TEST wins major contract, shares rally on fantastic success",
        "publisher": "UnitTest Wire",
        "link": "https://example.com/3",
        "published": None,
        "summary": "A big win that boosts confidence.",
    },
    # Two clearly negative headlines.
    {
        "title": "TEST plunges after disastrous earnings miss and awful guidance",
        "publisher": "UnitTest Wire",
        "link": "https://example.com/4",
        "published": None,
        "summary": "A terrible quarter disappoints everyone.",
    },
    {
        "title": "Lawsuit and fraud probe threaten TEST with horrible losses",
        "publisher": "UnitTest Wire",
        "link": "https://example.com/5",
        "published": None,
        "summary": "Serious legal trouble worries shareholders.",
    },
]


def patch_fetch_news(monkeypatch) -> None:
    """Replace fetch_news everywhere the sentiment agent might look it up."""

    def fake_fetch_news(ticker: str, max_items: int = 20) -> list[dict]:
        return [dict(item) for item in CANNED_NEWS[:max_items]]

    import alphadesk.agents.tools as tools_mod

    monkeypatch.setattr(tools_mod, "fetch_news", fake_fetch_news)

    import alphadesk.agents.sentiment as sentiment_mod

    if hasattr(sentiment_mod, "fetch_news"):
        monkeypatch.setattr(sentiment_mod, "fetch_news", fake_fetch_news)


def _run_pm(quant: QuantReport, fund: FundamentalReport, sent: SentimentReport):
    """Call run_pm, binding arguments by parameter name so the test does not
    depend on the exact ordering chosen by the agents module."""
    fn = portfolio_manager.run_pm
    sig = inspect.signature(fn)
    kwargs = {}
    for name in sig.parameters:
        low = name.lower()
        if "quant" in low:
            kwargs[name] = quant
        elif "fund" in low:
            kwargs[name] = fund
        elif "sent" in low:
            kwargs[name] = sent
        elif "tick" in low:
            kwargs[name] = "TEST"
    required = [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    if any(name not in kwargs for name in required):
        return fn(quant, fund, sent)  # fall back to conventional ordering
    return fn(**kwargs)


def _validate(thesis: InvestmentThesis, fund: FundamentalReport):
    """Call validate_thesis whether it takes the FundamentalReport or the
    raw list of retrieved chunk ids as its evidence argument."""
    fn = portfolio_manager.validate_thesis
    params = list(inspect.signature(fn).parameters.values())
    if len(params) == 1:
        return fn(thesis)
    second = params[1].name.lower()
    if "chunk" in second or second.endswith("ids"):
        return fn(thesis, fund.retrieved_chunk_ids)
    return fn(thesis, fund)


def _issue_text(result) -> str:
    """Normalize a validate_thesis result to one lowercase string
    ('' means no issues were reported)."""
    if result is None:
        return ""
    if isinstance(result, bool):
        return "" if result else "invalid"
    if isinstance(result, (list, tuple, set)):
        return " ".join(str(x) for x in result).lower()
    return str(result).lower()


# --------------------------------------------------------------------------- #
# Quantitative Analyst                                                         #
# --------------------------------------------------------------------------- #
def test_run_quant_produces_metrics_and_sql(seeded) -> None:
    report = run_quant("TEST")
    assert isinstance(report, QuantReport)
    assert report.ticker == "TEST"
    assert report.metrics.last_close is not None
    assert report.metrics.ma_50 is not None
    assert report.sql_queries, "the quant agent must record the SQL it executed"


# --------------------------------------------------------------------------- #
# Sentiment Analyst                                                            #
# --------------------------------------------------------------------------- #
def test_run_sentiment_scores_canned_news(seeded, monkeypatch) -> None:
    patch_fetch_news(monkeypatch)
    report = run_sentiment("TEST")
    assert isinstance(report, SentimentReport)
    assert -1.0 <= report.score <= 1.0
    assert report.n_articles == 5


# --------------------------------------------------------------------------- #
# Fundamental Analyst (RAG)                                                    #
# --------------------------------------------------------------------------- #
def test_run_fundamental_cites_only_retrieved_chunks(seeded) -> None:
    report = run_fundamental("TEST")
    assert isinstance(report, FundamentalReport)
    assert len(report.risk_factors) >= 3
    assert report.retrieved_chunk_ids, "retrieval should record chunk ids"

    all_citations = [c for rf in report.risk_factors for c in rf.citations]
    assert all_citations, "risk factors should carry citations in mock mode"
    for citation in all_citations:
        assert citation.chunk_id in report.retrieved_chunk_ids, (
            f"citation {citation.chunk_id!r} was not among the retrieved chunks"
        )


# --------------------------------------------------------------------------- #
# Portfolio Manager hallucination validator                                    #
# --------------------------------------------------------------------------- #
def test_validate_thesis_flags_fabricated_citation(seeded, monkeypatch) -> None:
    patch_fetch_news(monkeypatch)
    quant = run_quant("TEST")
    fund = run_fundamental("TEST")
    sent = run_sentiment("TEST")

    thesis = _run_pm(quant, fund, sent)
    assert isinstance(thesis, InvestmentThesis)

    bad = thesis.model_copy(deep=True)
    bad.risk_factors.append(
        RiskFactor(
            title="Fabricated risk",
            detail="Injected by the test suite to simulate a hallucination.",
            severity="high",
            citations=[
                Citation(
                    chunk_id="bogus",
                    source="10-K 2099 Item 1A",
                    quote="this quote does not exist in any filing",
                )
            ],
        )
    )

    text = _issue_text(_validate(bad, fund))
    assert text, "validator should report the fabricated citation"
    assert any(
        token in text for token in ("bogus", "citation", "chunk", "hallucin", "invalid")
    ), f"unexpected validator report: {text!r}"
