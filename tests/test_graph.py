"""End-to-end tests for the LangGraph orchestration (alphadesk.agents.graph)
in mock (no-LLM) mode with fully offline data."""
from __future__ import annotations

import pytest

from alphadesk.agents.graph import run_analysis, stream_analysis
from alphadesk.schemas import AgentEvent, InvestmentThesis

CANNED_NEWS = [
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


@pytest.fixture
def offline_news(monkeypatch):
    """Patch fetch_news in every namespace the sentiment agent may use."""

    def fake_fetch_news(ticker: str, max_items: int = 20) -> list[dict]:
        return [dict(item) for item in CANNED_NEWS[:max_items]]

    import alphadesk.agents.tools as tools_mod

    monkeypatch.setattr(tools_mod, "fetch_news", fake_fetch_news)

    import alphadesk.agents.sentiment as sentiment_mod

    if hasattr(sentiment_mod, "fetch_news"):
        monkeypatch.setattr(sentiment_mod, "fetch_news", fake_fetch_news)

    return fake_fetch_news


def test_run_analysis_returns_valid_thesis(seeded, offline_news) -> None:
    thesis = run_analysis("TEST")
    assert isinstance(thesis, InvestmentThesis)
    assert thesis.ticker_symbol == "TEST"
    assert thesis.final_recommendation in {"BUY", "HOLD", "SELL"}
    assert 0.0 <= thesis.confidence <= 1.0
    assert thesis.quantitative_metrics.last_close is not None


def test_stream_analysis_emits_all_agents_and_final_event(
    seeded, offline_news
) -> None:
    events = list(stream_analysis("TEST"))
    assert events, "stream_analysis should yield events"
    assert all(isinstance(e, AgentEvent) for e in events)

    agents_seen = {e.agent for e in events}
    for agent in ("quant", "fundamental", "sentiment", "portfolio_manager"):
        assert agent in agents_seen, f"no event emitted by the {agent} agent"

    final = events[-1]
    assert final.type == "final"
    assert final.payload is not None

    # The final payload must round-trip through the strict schema.
    thesis = InvestmentThesis.model_validate(final.payload)
    assert thesis.ticker_symbol == "TEST"
    assert thesis.final_recommendation in {"BUY", "HOLD", "SELL"}
