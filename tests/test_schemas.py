"""Contract tests for the Pydantic schemas in alphadesk.schemas."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from alphadesk.schemas import (
    AnalyzeRequest,
    InvestmentThesis,
    QuantMetrics,
    SentimentReport,
)


def _thesis_kwargs(**overrides) -> dict:
    """Minimal valid keyword arguments for InvestmentThesis."""
    base = dict(
        ticker_symbol="TEST",
        quantitative_metrics=QuantMetrics(last_close=100.0),
        risk_factors=[],
        news_sentiment_score=0.1,
        final_recommendation="HOLD",
        confidence=0.5,
    )
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# AnalyzeRequest ticker cleaning / validation                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("nvda", "NVDA"),
        ("  aapl  ", "AAPL"),
        ("brk.b", "BRK.B"),
        ("bf-b", "BF-B"),
        ("^gspc", "^GSPC"),
    ],
)
def test_analyze_request_cleans_ticker(raw: str, expected: str) -> None:
    assert AnalyzeRequest(ticker=raw).ticker == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "nv da",              # embedded space
        "abcdefghijk",        # 11 chars, over the 10-char limit
        "$spy",               # forbidden character
        "nvda;drop",          # SQL-injection style garbage
        "nvda!!",
    ],
)
def test_analyze_request_rejects_garbage(raw: str) -> None:
    with pytest.raises(ValidationError):
        AnalyzeRequest(ticker=raw)


# --------------------------------------------------------------------------- #
# InvestmentThesis strictness                                                  #
# --------------------------------------------------------------------------- #
def test_thesis_accepts_valid_payload_and_uppercases_ticker() -> None:
    thesis = InvestmentThesis(**_thesis_kwargs(ticker_symbol="  nvda "))
    assert thesis.ticker_symbol == "NVDA"
    assert thesis.final_recommendation == "HOLD"


@pytest.mark.parametrize("bad_confidence", [-0.01, 1.01, 5.0])
def test_thesis_rejects_out_of_range_confidence(bad_confidence: float) -> None:
    with pytest.raises(ValidationError):
        InvestmentThesis(**_thesis_kwargs(confidence=bad_confidence))


@pytest.mark.parametrize("bad_reco", ["STRONG BUY", "buy", "SHORT", "", "MAYBE"])
def test_thesis_rejects_bad_recommendation(bad_reco: str) -> None:
    with pytest.raises(ValidationError):
        InvestmentThesis(**_thesis_kwargs(final_recommendation=bad_reco))


@pytest.mark.parametrize("bad_score", [-1.5, 2.0])
def test_thesis_rejects_out_of_range_sentiment_score(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        InvestmentThesis(**_thesis_kwargs(news_sentiment_score=bad_score))


# --------------------------------------------------------------------------- #
# SentimentReport.label_for boundary values                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (-1.0, "very negative"),
        (-0.5, "very negative"),   # boundary: <= -0.5
        (-0.49, "negative"),
        (-0.15, "negative"),       # boundary: <= -0.15
        (-0.14, "neutral"),
        (0.0, "neutral"),
        (0.14, "neutral"),         # boundary: < 0.15
        (0.15, "positive"),
        (0.49, "positive"),        # boundary: < 0.5
        (0.5, "very positive"),
        (1.0, "very positive"),
    ],
)
def test_sentiment_label_boundaries(score: float, expected: str) -> None:
    assert SentimentReport.label_for(score) == expected
