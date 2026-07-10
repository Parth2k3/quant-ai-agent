"""Agent 4: Portfolio manager (synthesizer with self-correction).

The recommendation is anchored by a deterministic rubric so the desk stays
grounded even when an LLM is writing the narrative: numeric and structured
fields are copied from the analyst reports in code, the LLM only produces
prose, and :func:`validate_thesis` catches hallucinated citations, mutated
numbers and rubric contradictions so the graph can request a revision.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, Field

from alphadesk.agents.llm_utils import llm_json
from alphadesk.llm import get_chat_model
from alphadesk.schemas import (
    AgentEvent,
    FundamentalReport,
    InvestmentThesis,
    QuantReport,
    Recommendation,
    SentimentReport,
)

_BUY_THRESHOLD = 0.20
_SELL_THRESHOLD = -0.20


class _LLMNarrative(BaseModel):
    bull_case: str = ""
    bear_case: str = ""
    rationale: str = ""
    final_recommendation: Recommendation = "HOLD"
    confidence: float = Field(0.5, ge=0.0, le=1.0)


def _event(type_: str, content: str, payload: Optional[dict] = None) -> AgentEvent:
    return AgentEvent(agent="portfolio_manager", type=type_, content=content, payload=payload)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _fmt(value: Optional[float], template: str = "{:.2f}") -> str:
    return "n/a" if value is None else template.format(value)


# --------------------------------------------------------------------------- #
# Deterministic rubric                                                          #
# --------------------------------------------------------------------------- #
def rubric_score(
    quant: QuantReport, sentiment: SentimentReport, fundamental: FundamentalReport
) -> tuple[float, dict]:
    """Deterministic composite score in [-1, 1] with a component breakdown.

    Components:
    - trend: +0.35 for bullish alignment (close > ma_50 > ma_200), -0.35 for
      bearish alignment (close < ma_50 < ma_200); +/-0.10 when the close is
      above/below both averages without full alignment; 0 otherwise.
    - momentum: clamp(2 * return_3m, -0.25, +0.25).
    - rsi: -0.15 if rsi_14 > 75 (overbought), +0.10 if rsi_14 < 30 (oversold).
    - volatility: -0.15 if annualized_volatility > 0.6.
    - sentiment: 0.30 * news sentiment score.
    - risk_drag: -0.08 per high-severity risk factor, floored at -0.25.

    Missing inputs contribute 0 and add an entry to ``breakdown['notes']``.
    """
    notes: list[str] = []
    m = quant.metrics

    trend = 0.0
    if m.last_close is not None and m.ma_50 is not None and m.ma_200 is not None:
        if m.last_close > m.ma_50 > m.ma_200:
            trend = 0.35
        elif m.last_close < m.ma_50 < m.ma_200:
            trend = -0.35
        elif m.last_close > m.ma_50 and m.last_close > m.ma_200:
            trend = 0.10
        elif m.last_close < m.ma_50 and m.last_close < m.ma_200:
            trend = -0.10
    else:
        notes.append("trend component skipped: missing close or moving averages")

    if m.return_3m is not None:
        momentum = _clamp(2.0 * m.return_3m, -0.25, 0.25)
    else:
        momentum = 0.0
        notes.append("momentum component skipped: missing return_3m")

    rsi_component = 0.0
    if m.rsi_14 is None:
        notes.append("rsi component skipped: missing rsi_14")
    elif m.rsi_14 > 75:
        rsi_component = -0.15
    elif m.rsi_14 < 30:
        rsi_component = 0.10

    volatility_component = 0.0
    if m.annualized_volatility is None:
        notes.append("volatility component skipped: missing annualized_volatility")
    elif m.annualized_volatility > 0.6:
        volatility_component = -0.15

    sentiment_component = 0.30 * sentiment.score
    if sentiment.n_articles == 0:
        notes.append("sentiment based on zero articles (neutral)")

    high_risks = sum(1 for r in fundamental.risk_factors if r.severity == "high")
    risk_drag = max(-0.25, -0.08 * high_risks)
    if not fundamental.risk_factors:
        notes.append("risk drag skipped: no risk factors available")

    composite = _clamp(
        trend + momentum + rsi_component + volatility_component + sentiment_component + risk_drag,
        -1.0,
        1.0,
    )
    composite = round(composite, 4)
    breakdown = {
        "trend": round(trend, 4),
        "momentum": round(momentum, 4),
        "rsi": round(rsi_component, 4),
        "volatility": round(volatility_component, 4),
        "sentiment": round(sentiment_component, 4),
        "risk_drag": round(risk_drag, 4),
        "composite": composite,
        "notes": notes,
    }
    return composite, breakdown


def recommendation_from_score(score: float) -> Recommendation:
    """BUY if score >= 0.20, SELL if score <= -0.20, otherwise HOLD."""
    if score >= _BUY_THRESHOLD:
        return "BUY"
    if score <= _SELL_THRESHOLD:
        return "SELL"
    return "HOLD"


# --------------------------------------------------------------------------- #
# Deterministic narrative templates (mock mode / LLM fallback)                  #
# --------------------------------------------------------------------------- #
def _mock_bull_case(
    ticker: str, quant: QuantReport, sentiment: SentimentReport
) -> str:
    m = quant.metrics
    points: list[str] = []
    if m.last_close is not None and m.ma_50 is not None and m.last_close > m.ma_50:
        points.append(
            f"price {_fmt(m.last_close)} holds above its 50-day average {_fmt(m.ma_50)}"
        )
    if m.return_3m is not None and m.return_3m > 0:
        points.append(f"three-month return of {m.return_3m * 100:+.1f}%")
    if m.return_1y is not None and m.return_1y > 0:
        points.append(f"one-year return of {m.return_1y * 100:+.1f}%")
    if m.rsi_14 is not None and m.rsi_14 < 30:
        points.append(f"an oversold RSI of {m.rsi_14:.1f} that leaves room for a rebound")
    if m.annualized_volatility is not None and m.annualized_volatility < 0.25:
        points.append(f"a low volatility regime ({m.annualized_volatility:.2f} annualized)")
    if sentiment.score >= 0.15:
        detail = f"news sentiment is {sentiment.label} ({sentiment.score:+.2f})"
        if sentiment.top_positive:
            detail += f", led by '{sentiment.top_positive[0].title}'"
        points.append(detail)
    if not points:
        return (
            f"The bull case for {ticker} is thin: few positive drivers are visible "
            "in the current price, sentiment or filing data."
        )
    return f"The bull case for {ticker}: " + "; ".join(points) + "."


def _mock_bear_case(
    ticker: str,
    quant: QuantReport,
    sentiment: SentimentReport,
    fundamental: FundamentalReport,
) -> str:
    m = quant.metrics
    points: list[str] = []
    if m.last_close is not None and m.ma_200 is not None and m.last_close < m.ma_200:
        points.append(
            f"price {_fmt(m.last_close)} sits below its 200-day average {_fmt(m.ma_200)}"
        )
    if m.return_3m is not None and m.return_3m < 0:
        points.append(f"three-month return of {m.return_3m * 100:+.1f}%")
    if m.max_drawdown_1y is not None:
        points.append(f"a one-year max drawdown of {m.max_drawdown_1y * 100:.1f}%")
    if m.annualized_volatility is not None and m.annualized_volatility > 0.45:
        points.append(f"elevated volatility ({m.annualized_volatility:.2f} annualized)")
    if m.rsi_14 is not None and m.rsi_14 > 70:
        points.append(f"an overbought RSI of {m.rsi_14:.1f}")
    if sentiment.score <= -0.15:
        detail = f"news sentiment is {sentiment.label} ({sentiment.score:+.2f})"
        if sentiment.top_negative:
            detail += f", led by '{sentiment.top_negative[0].title}'"
        points.append(detail)
    key_risks = [r.title for r in fundamental.risk_factors if r.severity == "high"][:3]
    if not key_risks:
        key_risks = [r.title for r in fundamental.risk_factors[:2]]
    if key_risks:
        points.append("disclosed filing risks include " + "; ".join(key_risks))
    if not points:
        return (
            f"The bear case for {ticker} is limited on current data, though normal "
            "market and execution risks apply."
        )
    return f"The bear case for {ticker}: " + "; ".join(points) + "."


def _mock_rationale(
    ticker: str,
    composite: float,
    breakdown: dict,
    recommendation: Recommendation,
    confidence: float,
    validation_notes: Optional[list[str]],
) -> str:
    text = (
        f"Deterministic rubric composite for {ticker} is {composite:+.2f} "
        f"(trend {breakdown['trend']:+.2f}, momentum {breakdown['momentum']:+.2f}, "
        f"rsi {breakdown['rsi']:+.2f}, volatility {breakdown['volatility']:+.2f}, "
        f"sentiment {breakdown['sentiment']:+.2f}, risk drag {breakdown['risk_drag']:+.2f}), "
        f"which maps to {recommendation} at {confidence:.2f} confidence."
    )
    notes = breakdown.get("notes") or []
    if notes:
        text += " Data notes: " + "; ".join(notes) + "."
    if validation_notes:
        text += " Validator feedback addressed: " + "; ".join(validation_notes) + "."
    return text


# --------------------------------------------------------------------------- #
# Synthesis                                                                     #
# --------------------------------------------------------------------------- #
def run_pm(
    ticker: str,
    fundamental: FundamentalReport,
    quant: QuantReport,
    sentiment: SentimentReport,
    validation_notes: Optional[list[str]] = None,
) -> tuple[InvestmentThesis, list[AgentEvent]]:
    """Synthesize the final :class:`InvestmentThesis` from the three reports.

    Numeric and structured fields are copied from the reports in code; the
    LLM (when available) only writes the narrative fields. A BUY-vs-SELL
    contradiction with the deterministic rubric is overridden in favour of
    the rubric and noted in the rationale.
    """
    ticker = ticker.strip().upper()
    round_label = " (revision round)" if validation_notes else ""
    events: list[AgentEvent] = [
        _event("status", f"synthesizing investment thesis for {ticker}{round_label}")
    ]
    composite, breakdown = rubric_score(quant, sentiment, fundamental)
    rubric_rec = recommendation_from_score(composite)
    events.append(
        _event(
            "tool_result",
            f"rubric composite {composite:+.2f} -> {rubric_rec}",
            {"breakdown": breakdown, "recommendation": rubric_rec},
        )
    )
    all_warnings = _dedupe(
        list(fundamental.warnings) + list(quant.warnings) + list(sentiment.warnings)
    )

    narrative: Optional[_LLMNarrative] = None
    model = get_chat_model()
    if model is not None:
        payload: dict[str, Any] = {
            "quant": {
                "metrics": quant.metrics.model_dump(mode="json"),
                "commentary": quant.commentary,
                "warnings": quant.warnings,
            },
            "fundamental": {
                "summary": fundamental.summary,
                "risk_factors": [
                    {"title": r.title, "severity": r.severity, "detail": r.detail[:300]}
                    for r in fundamental.risk_factors
                ],
                "warnings": fundamental.warnings,
            },
            "sentiment": {
                "score": sentiment.score,
                "label": sentiment.label,
                "n_articles": sentiment.n_articles,
                "top_positive": [n.title for n in sentiment.top_positive],
                "top_negative": [n.title for n in sentiment.top_negative],
                "warnings": sentiment.warnings,
            },
            "deterministic_rubric": {
                "composite": composite,
                "breakdown": {k: v for k, v in breakdown.items() if k != "notes"},
                "notes": breakdown.get("notes", []),
                "recommendation": rubric_rec,
            },
        }
        system = (
            "You are the portfolio manager of a hedge fund analyst desk. Synthesize "
            "the analyst reports into an investment thesis narrative. Use ONLY facts "
            "present in the reports; never invent numbers. The deterministic rubric "
            "recommendation is authoritative guidance."
        )
        user = f"Ticker: {ticker}\nAnalyst reports:\n{json.dumps(payload, default=str)}"
        if validation_notes:
            user += (
                "\n\nA validator rejected the previous draft with these problems; "
                "fix all of them: " + "; ".join(validation_notes)
            )
        user += (
            "\n\nReturn JSON with: bull_case, bear_case, rationale, "
            "final_recommendation (BUY|HOLD|SELL) and confidence (0..1)."
        )
        events.append(_event("status", "asking LLM for the thesis narrative"))
        narrative = llm_json(model, system, user, _LLMNarrative)
        if narrative is None:
            all_warnings = _dedupe(
                all_warnings + ["LLM narrative generation failed; deterministic narrative used"]
            )
            events.append(
                _event("warning", "LLM narrative failed; using deterministic narrative")
            )

    if narrative is not None:
        recommendation = narrative.final_recommendation
        confidence = round(_clamp(float(narrative.confidence), 0.0, 1.0), 2)
        bull_case = narrative.bull_case.strip()
        bear_case = narrative.bear_case.strip()
        rationale = narrative.rationale.strip()
        if {recommendation, rubric_rec} == {"BUY", "SELL"}:
            rationale += (
                f" [Note: the model recommended {recommendation}, contradicting the "
                f"deterministic rubric ({rubric_rec}, composite {composite:+.2f}); "
                "the rubric recommendation was applied.]"
            )
            recommendation = rubric_rec
            events.append(
                _event("warning", f"model recommendation overridden by rubric: {rubric_rec}")
            )
        if not bull_case:
            bull_case = _mock_bull_case(ticker, quant, sentiment)
        if not bear_case:
            bear_case = _mock_bear_case(ticker, quant, sentiment, fundamental)
    else:
        recommendation = rubric_rec
        confidence = min(0.9, 0.45 + abs(composite))
        if all_warnings:
            confidence = max(0.05, confidence - 0.10)
        confidence = round(confidence, 2)
        bull_case = _mock_bull_case(ticker, quant, sentiment)
        bear_case = _mock_bear_case(ticker, quant, sentiment, fundamental)
        rationale = _mock_rationale(
            ticker, composite, breakdown, recommendation, confidence, validation_notes
        )

    thesis = InvestmentThesis(
        ticker_symbol=ticker,
        quantitative_metrics=quant.metrics.model_copy(deep=True),
        risk_factors=[r.model_copy(deep=True) for r in fundamental.risk_factors],
        news_sentiment_score=sentiment.score,
        news_sentiment_label=sentiment.label,
        fundamental_summary=fundamental.summary,
        bull_case=bull_case,
        bear_case=bear_case,
        final_recommendation=recommendation,
        confidence=confidence,
        rationale=rationale,
        data_quality_warnings=all_warnings,
    )
    events.append(
        _event(
            "message",
            f"recommendation {recommendation} (confidence {confidence:.2f})",
            {"recommendation": recommendation, "confidence": confidence},
        )
    )
    return thesis, events


# --------------------------------------------------------------------------- #
# Self-correction validator                                                     #
# --------------------------------------------------------------------------- #
def validate_thesis(
    thesis: InvestmentThesis,
    fundamental: FundamentalReport,
    quant: QuantReport,
    sentiment: SentimentReport,
) -> list[str]:
    """Cross-check the thesis against the analyst reports.

    Checks: (a) every citation chunk id was actually retrieved (hallucination
    guard); (b) the sentiment score was copied unchanged; (c) every
    quantitative metric was copied unchanged; (d) the recommendation does not
    contradict the deterministic rubric by two notches (BUY vs SELL);
    (e) confidence lies in [0, 1]. Returns human-readable problems; an empty
    list means the thesis is valid.
    """
    problems: list[str] = []

    retrieved = set(fundamental.retrieved_chunk_ids)
    for risk in thesis.risk_factors:
        for citation in risk.citations:
            if citation.chunk_id not in retrieved:
                problems.append(
                    f"risk factor '{risk.title}' cites chunk id '{citation.chunk_id}' "
                    "that was never retrieved (possible hallucination)"
                )

    if abs(thesis.news_sentiment_score - sentiment.score) > 1e-6:
        problems.append(
            f"news_sentiment_score {thesis.news_sentiment_score} does not match the "
            f"sentiment report score {sentiment.score}"
        )

    expected_metrics = quant.metrics.model_dump()
    actual_metrics = thesis.quantitative_metrics.model_dump()
    for field, expected in expected_metrics.items():
        actual = actual_metrics.get(field)
        if expected is None and actual is None:
            continue
        if isinstance(expected, float) and isinstance(actual, (int, float)):
            if abs(expected - float(actual)) > 1e-9:
                problems.append(
                    f"quantitative metric '{field}' was altered "
                    f"({actual!r} vs report value {expected!r})"
                )
        elif actual != expected:
            problems.append(
                f"quantitative metric '{field}' was altered "
                f"({actual!r} vs report value {expected!r})"
            )

    composite, _ = rubric_score(quant, sentiment, fundamental)
    rubric_rec = recommendation_from_score(composite)
    if {thesis.final_recommendation, rubric_rec} == {"BUY", "SELL"}:
        problems.append(
            f"recommendation {thesis.final_recommendation} contradicts the deterministic "
            f"rubric ({rubric_rec}, composite {composite:+.2f}) by two notches"
        )

    if not 0.0 <= thesis.confidence <= 1.0:
        problems.append(f"confidence {thesis.confidence} is outside [0, 1]")

    return problems
