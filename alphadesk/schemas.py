"""Pydantic contracts for every artifact exchanged between agents or served
by the API. Financial consumers cannot handle loose text, so the Portfolio
Manager's final output (InvestmentThesis) is strictly typed and validated.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Recommendation = Literal["BUY", "HOLD", "SELL"]
SentimentLabel = Literal["very negative", "negative", "neutral", "positive", "very positive"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Quantitative Analyst output                                                  #
# --------------------------------------------------------------------------- #
class QuantMetrics(BaseModel):
    """Statistical snapshot computed from the price warehouse via SQL."""

    last_close: Optional[float] = None
    ma_50: Optional[float] = Field(None, description="50-day simple moving average of close")
    ma_200: Optional[float] = Field(None, description="200-day simple moving average of close")
    annualized_volatility: Optional[float] = Field(
        None, description="Std dev of daily log returns over ~1y, annualized (sqrt(252))"
    )
    rsi_14: Optional[float] = Field(None, ge=0, le=100, description="14-day RSI")
    max_drawdown_1y: Optional[float] = Field(None, description="Max peak-to-trough drawdown over 1y, as a negative fraction")
    return_1m: Optional[float] = Field(None, description="Simple return over ~21 trading days")
    return_3m: Optional[float] = None
    return_1y: Optional[float] = None
    avg_volume_30d: Optional[float] = None
    as_of: Optional[date] = Field(None, description="Date of the most recent price row used")


class QuantReport(BaseModel):
    ticker: str
    metrics: QuantMetrics = Field(default_factory=QuantMetrics)
    sql_queries: list[str] = Field(default_factory=list, description="The SQL actually executed")
    commentary: str = ""
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Fundamental Analyst (RAG) output                                             #
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    chunk_id: str
    source: str = Field("", description="e.g. '10-K 2024 Item 1A'")
    quote: str = Field("", description="Short verbatim excerpt supporting the claim")
    score: Optional[float] = None


class RiskFactor(BaseModel):
    title: str
    detail: str
    severity: Literal["low", "medium", "high"] = "medium"
    citations: list[Citation] = Field(default_factory=list)


class FundamentalReport(BaseModel):
    ticker: str
    summary: str = ""
    risk_factors: list[RiskFactor] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Every chunk id retrieved; the validator uses this to detect hallucinated citations",
    )
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Sentiment Analyst output                                                     #
# --------------------------------------------------------------------------- #
class NewsItem(BaseModel):
    title: str
    publisher: str = ""
    link: str = ""
    published: Optional[datetime] = None
    sentiment_score: float = Field(0.0, ge=-1.0, le=1.0, description="VADER compound score")


class SentimentReport(BaseModel):
    ticker: str
    score: float = Field(0.0, ge=-1.0, le=1.0, description="Volume-weighted mean compound score")
    label: SentimentLabel = "neutral"
    n_articles: int = 0
    top_positive: list[NewsItem] = Field(default_factory=list)
    top_negative: list[NewsItem] = Field(default_factory=list)
    commentary: str = ""
    warnings: list[str] = Field(default_factory=list)

    @staticmethod
    def label_for(score: float) -> SentimentLabel:
        if score <= -0.5:
            return "very negative"
        if score <= -0.15:
            return "negative"
        if score < 0.15:
            return "neutral"
        if score < 0.5:
            return "positive"
        return "very positive"


# --------------------------------------------------------------------------- #
# Portfolio Manager final output (the strict JSON payload)                     #
# --------------------------------------------------------------------------- #
class InvestmentThesis(BaseModel):
    ticker_symbol: str
    generated_at: datetime = Field(default_factory=utcnow)
    quantitative_metrics: QuantMetrics
    risk_factors: list[RiskFactor]
    news_sentiment_score: float = Field(ge=-1.0, le=1.0)
    news_sentiment_label: SentimentLabel = "neutral"
    fundamental_summary: str = ""
    bull_case: str = ""
    bear_case: str = ""
    final_recommendation: Recommendation
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    data_quality_warnings: list[str] = Field(default_factory=list)

    @field_validator("ticker_symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()


# --------------------------------------------------------------------------- #
# Orchestration events (streamed over the API to the dashboard)                #
# --------------------------------------------------------------------------- #
class AgentEvent(BaseModel):
    agent: str = Field(description="fundamental | quant | sentiment | portfolio_manager | system")
    type: Literal["status", "tool_call", "tool_result", "message", "warning", "final"] = "status"
    content: str = ""
    payload: Optional[dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=utcnow)


class AnalyzeRequest(BaseModel):
    ticker: str

    @field_validator("ticker")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = v.strip().upper()
        if not v or len(v) > 10 or not all(c.isalnum() or c in ".-^" for c in v):
            raise ValueError("invalid ticker symbol")
        return v
