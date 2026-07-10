"""Agent 3: News sentiment analyst.

Headlines come from :func:`alphadesk.agents.tools.fetch_news`; every item is
scored with VADER on title + summary and aggregated with a recency-weighted
average (exponential half-life of 72 hours; items with unknown dates get a
fixed weight of 0.5). The numeric score ALWAYS comes from VADER; in LLM mode
the model only writes a short commentary about the already-computed numbers.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel

from alphadesk.agents import tools
from alphadesk.agents.llm_utils import llm_json
from alphadesk.config import get_settings
from alphadesk.llm import get_chat_model
from alphadesk.schemas import AgentEvent, NewsItem, SentimentReport

_HALF_LIFE_HOURS = 72.0
_UNKNOWN_DATE_WEIGHT = 0.5
_MIN_WEIGHT = 0.01


class _LLMCommentary(BaseModel):
    commentary: str = ""


def _event(type_: str, content: str, payload: Optional[dict] = None) -> AgentEvent:
    return AgentEvent(agent="sentiment", type=type_, content=content, payload=payload)


@lru_cache
def _get_analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def _recency_weight(published: Optional[datetime], now: datetime) -> float:
    """Exponential decay with a 72-hour half-life; unknown dates weigh 0.5."""
    if published is None:
        return _UNKNOWN_DATE_WEIGHT
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    age_hours = max(0.0, (now - published).total_seconds() / 3600.0)
    return max(_MIN_WEIGHT, math.exp(-math.log(2.0) * age_hours / _HALF_LIFE_HOURS))


def _template_commentary(
    ticker: str,
    label: str,
    score: float,
    n_articles: int,
    top_positive: list[NewsItem],
    top_negative: list[NewsItem],
) -> str:
    parts = [
        f"News flow for {ticker} is {label} with a recency-weighted VADER score of "
        f"{score:+.2f} across {n_articles} article(s)."
    ]
    if top_positive:
        parts.append(f"Most positive headline: '{top_positive[0].title}'.")
    if top_negative:
        parts.append(f"Most negative headline: '{top_negative[0].title}'.")
    return " ".join(parts)


def run_sentiment(ticker: str) -> tuple[SentimentReport, list[AgentEvent]]:
    """Run the news sentiment analysis for *ticker*.

    Returns the report plus the agent events emitted along the way. Never
    raises for data problems: warnings are recorded on the report instead.
    """
    ticker = ticker.strip().upper()
    events: list[AgentEvent] = [
        _event("status", f"starting sentiment analysis for {ticker}"),
        _event("tool_call", f"fetch_news: {ticker}", {"ticker": ticker}),
    ]
    max_items = get_settings().news_max_items
    try:
        articles = tools.fetch_news(ticker, max_items=max_items)
    except Exception:  # fetch_news should never raise, but stay defensive
        articles = []
    events.append(_event("tool_result", f"{len(articles)} article(s) fetched"))

    if not articles:
        warning = f"no recent news found for {ticker}"
        events.append(_event("warning", warning))
        report = SentimentReport(
            ticker=ticker,
            score=0.0,
            label="neutral",
            n_articles=0,
            commentary=f"No recent news coverage was found for {ticker}; "
            "sentiment defaults to neutral.",
            warnings=[warning],
        )
        return report, events

    try:
        analyzer = _get_analyzer()
    except Exception as exc:
        warning = f"sentiment analyzer unavailable: {exc}"
        events.append(_event("warning", warning))
        report = SentimentReport(
            ticker=ticker,
            score=0.0,
            label="neutral",
            n_articles=len(articles),
            commentary="Sentiment scoring was unavailable; defaulting to neutral.",
            warnings=[warning],
        )
        return report, events

    now = datetime.now(timezone.utc)
    items: list[NewsItem] = []
    weighted_sum = 0.0
    weight_total = 0.0
    for article in articles:
        text = f"{article.get('title', '')}. {article.get('summary', '')}".strip()
        try:
            compound = float(analyzer.polarity_scores(text)["compound"])
        except Exception:
            compound = 0.0
        compound = max(-1.0, min(1.0, compound))
        weight = _recency_weight(article.get("published"), now)
        weighted_sum += weight * compound
        weight_total += weight
        items.append(
            NewsItem(
                title=str(article.get("title", "")),
                publisher=str(article.get("publisher", "")),
                link=str(article.get("link", "")),
                published=article.get("published"),
                sentiment_score=round(compound, 4),
            )
        )

    score = round(weighted_sum / weight_total, 4) if weight_total > 0 else 0.0
    score = max(-1.0, min(1.0, score))
    label = SentimentReport.label_for(score)
    top_positive = sorted(
        (n for n in items if n.sentiment_score > 0),
        key=lambda n: n.sentiment_score,
        reverse=True,
    )[:3]
    top_negative = sorted(
        (n for n in items if n.sentiment_score < 0), key=lambda n: n.sentiment_score
    )[:3]

    commentary = ""
    model = get_chat_model()
    if model is not None:
        headlines = "\n".join(
            f"({n.sentiment_score:+.2f}) {n.title}" for n in items[:12]
        )
        system = (
            "You are a market news analyst. The sentiment score below was computed "
            "with VADER and is authoritative; do not change it or invent numbers."
        )
        user = (
            f"Ticker: {ticker}\nComputed sentiment: {score:+.2f} ({label}) from "
            f"{len(items)} articles.\nScored headlines:\n{headlines}\n\n"
            "Write a 2-3 sentence commentary on the news tone. Return JSON with a "
            "single field: commentary."
        )
        draft = llm_json(model, system, user, _LLMCommentary)
        if draft is not None and draft.commentary.strip():
            commentary = draft.commentary.strip()
    if not commentary:
        commentary = _template_commentary(
            ticker, label, score, len(items), top_positive, top_negative
        )

    report = SentimentReport(
        ticker=ticker,
        score=score,
        label=label,
        n_articles=len(items),
        top_positive=top_positive,
        top_negative=top_negative,
        commentary=commentary,
        warnings=[],
    )
    events.append(
        _event(
            "message",
            f"sentiment {label} ({score:+.2f}) from {len(items)} article(s)",
            {"score": score, "label": label},
        )
    )
    return report, events
