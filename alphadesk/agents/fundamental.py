"""Agent 1: Fundamental analyst (RAG over indexed SEC filings).

Runs five canned research queries against the vector store, then either asks
the LLM to synthesize a summary and cited risk factors from the retrieved
chunks (LLM mode), or derives one risk factor per research theme from the
best distinct chunk (mock mode). Citations always point at chunks that were
actually retrieved; anything else is discarded and counted.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from alphadesk import vectorstore
from alphadesk.agents import tools
from alphadesk.agents.llm_utils import llm_json
from alphadesk.llm import get_chat_model
from alphadesk.schemas import AgentEvent, Citation, FundamentalReport, RiskFactor

RESEARCH_QUERIES: list[tuple[str, str]] = [
    ("Business risk overview", "business risk factors overview"),
    ("Supply chain and manufacturing", "supply chain and manufacturing risks"),
    ("Competition and market share", "competition and market share risks"),
    ("Regulatory, legal and compliance", "regulatory legal and compliance risks"),
    ("Liquidity, debt and financial", "liquidity debt and financial risks"),
]

_SEVERITY_PRIMARY = ("material", "significant", "adverse", "substantial")
_SEVERITY_AGGRAVATOR = (
    "concentration",
    "single supplier",
    "sole supplier",
    "single source",
    "sole source",
    "litigation",
    "indebtedness",
    "covenant",
    "sanction",
    "export control",
    "going concern",
    "breach",
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_MAX_LLM_CHUNKS = 20
_CHUNK_TEXT_CAP = 700


class _LLMRiskFactor(BaseModel):
    title: str = ""
    detail: str = ""
    severity: Literal["low", "medium", "high"] = "medium"
    citation_chunk_ids: list[str] = Field(default_factory=list)


class _LLMFundamentalDraft(BaseModel):
    summary: str = ""
    risk_factors: list[_LLMRiskFactor] = Field(default_factory=list)


def _event(type_: str, content: str, payload: Optional[dict] = None) -> AgentEvent:
    return AgentEvent(agent="fundamental", type=type_, content=content, payload=payload)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def _lead(text: str, n_sentences: int = 2, max_chars: int = 500) -> str:
    """First *n_sentences* of *text*, capped and terminated with punctuation."""
    sents = _sentences(text)
    out = " ".join(sents[:n_sentences]).strip() if sents else text.strip()[:max_chars]
    if len(out) > max_chars:
        out = out[: max_chars - 3].rstrip() + "..."
    if out and out[-1] not in ".!?":
        out += "."
    return out


def _severity_for(text: str) -> Literal["low", "medium", "high"]:
    lowered = text.lower()
    primary = any(w in lowered for w in _SEVERITY_PRIMARY)
    aggravator = any(w in lowered for w in _SEVERITY_AGGRAVATOR)
    if primary and aggravator:
        return "high"
    if primary or aggravator:
        return "medium"
    return "low"


def _citation_from_chunk(chunk: dict) -> Citation:
    source = str(chunk.get("source", ""))
    section = str(chunk.get("section", "") or "").strip()
    if section:
        source = f"{source} {section}".strip()
    return Citation(
        chunk_id=str(chunk["id"]),
        source=source,
        quote=str(chunk.get("text", ""))[:200],
        score=chunk.get("score"),
    )


def _resolve_chunk_id(
    raw_id: str, chunks_by_id: dict[str, dict], index_to_id: dict[str, str]
) -> Optional[str]:
    """Map an LLM-cited id (exact id or listing index like '3' / '[3]') back
    to a real retrieved chunk id, or None if it was hallucinated."""
    candidate = str(raw_id).strip()
    if candidate in chunks_by_id:
        return candidate
    candidate = candidate.strip("[]").strip()
    if candidate in chunks_by_id:
        return candidate
    return index_to_id.get(candidate)


def _mock_report_parts(
    ticker: str,
    theme_hits: list[tuple[str, list[dict]]],
    chunks_by_id: dict[str, dict],
    n_retrieved: int,
) -> tuple[str, list[RiskFactor]]:
    """Deterministic summary + one risk factor per theme from the best
    distinct chunk (mock mode / LLM fallback)."""
    used: set[str] = set()
    risks: list[RiskFactor] = []
    for theme, hits in theme_hits:
        if not hits:
            continue
        pick = next((h for h in hits if h["id"] not in used), hits[0])
        used.add(pick["id"])
        risks.append(
            RiskFactor(
                title=theme,
                detail=_lead(str(pick.get("text", "")), 2),
                severity=_severity_for(str(pick.get("text", ""))),
                citations=[_citation_from_chunk(pick)],
            )
        )
    top_chunks = sorted(
        chunks_by_id.values(), key=lambda c: float(c.get("score") or 0.0), reverse=True
    )
    parts = [
        f"Filing-based review of {ticker} covered {n_retrieved} retrieved passages "
        f"across {len(RESEARCH_QUERIES)} research themes."
    ]
    if top_chunks:
        parts.append(f"Key disclosure: {_lead(str(top_chunks[0].get('text', '')), 1)}")
    if len(top_chunks) > 1:
        parts.append(f"Additional disclosure: {_lead(str(top_chunks[1].get('text', '')), 1)}")
    titles = ", ".join(r.title for r in risks[:3]) or "none identified"
    parts.append(f"The most prominent disclosed risk themes are: {titles}.")
    return " ".join(parts), risks


def run_fundamental(ticker: str) -> tuple[FundamentalReport, list[AgentEvent]]:
    """Run the fundamental (RAG) analysis for *ticker*.

    Returns the report plus the agent events emitted along the way. Never
    raises for data problems: warnings are recorded on the report instead.
    """
    ticker = ticker.strip().upper()
    events: list[AgentEvent] = [
        _event("status", f"starting fundamental analysis for {ticker}")
    ]

    try:
        n_indexed = vectorstore.count(ticker)
    except Exception as exc:
        warning = f"vector store unavailable: {exc}"
        events.append(_event("warning", warning))
        return FundamentalReport(ticker=ticker, warnings=[warning]), events

    if n_indexed == 0:
        warning = f"no filings indexed for {ticker}"
        events.append(_event("warning", warning))
        return FundamentalReport(ticker=ticker, warnings=[warning]), events

    # ------------------------------------------------------------------ #
    # Retrieval: five canned research queries, ticker-filtered.           #
    # ------------------------------------------------------------------ #
    chunks_by_id: dict[str, dict] = {}
    theme_hits: list[tuple[str, list[dict]]] = []
    warnings: list[str] = []
    for theme, query in RESEARCH_QUERIES:
        events.append(
            _event("tool_call", f"vector_search: {query}", {"query": query, "ticker": ticker})
        )
        try:
            hits = tools.vector_search(query, ticker)
        except Exception as exc:
            hits = []
            warnings.append(f"retrieval failed for query '{query}': {exc}")
            events.append(_event("warning", warnings[-1]))
        hits = sorted(hits, key=lambda h: float(h.get("score") or 0.0), reverse=True)
        for hit in hits:
            chunks_by_id.setdefault(str(hit["id"]), hit)
        if hits:
            best = hits[0]
            events.append(
                _event(
                    "tool_result",
                    f"{len(hits)} hits; best source: {best.get('source', '')} "
                    f"(score {float(best.get('score') or 0.0):.3f})",
                    {"hits": len(hits), "best_source": best.get("source", "")},
                )
            )
        else:
            events.append(_event("tool_result", "0 hits", {"hits": 0}))
        theme_hits.append((theme, hits))

    retrieved_ids = list(chunks_by_id)
    if not retrieved_ids:
        warning = f"no filing chunks retrieved for {ticker}"
        warnings.append(warning)
        events.append(_event("warning", warning))
        return (
            FundamentalReport(ticker=ticker, warnings=warnings),
            events,
        )

    # ------------------------------------------------------------------ #
    # Synthesis: LLM mode with deterministic fallback.                    #
    # ------------------------------------------------------------------ #
    summary = ""
    risk_factors: list[RiskFactor] = []
    built = False
    model = get_chat_model()
    if model is not None:
        listed_ids = retrieved_ids[:_MAX_LLM_CHUNKS]
        index_to_id = {str(i): cid for i, cid in enumerate(listed_ids, start=1)}
        lines = []
        for i, cid in enumerate(listed_ids, start=1):
            chunk = chunks_by_id[cid]
            lines.append(
                f"[{i}] chunk_id={cid} source={chunk.get('source', '')} "
                f"section={chunk.get('section', '')}\n"
                f"{str(chunk.get('text', ''))[:_CHUNK_TEXT_CAP]}"
            )
        system = (
            "You are a fundamental analyst at a hedge fund. Using ONLY the numbered "
            "filing excerpts provided, write a concise business summary and extract "
            "the main risk factors. Cite evidence with the exact chunk_id values "
            "shown; never invent chunk ids or facts not present in the excerpts."
        )
        user = (
            f"Company ticker: {ticker}\n\nFiling excerpts:\n" + "\n\n".join(lines)
            + "\n\nReturn JSON with: summary (3-5 sentences) and risk_factors "
            "(at most 6; each with title, detail, severity one of low|medium|high, "
            "and citation_chunk_ids listing supporting chunk_id values)."
        )
        events.append(_event("status", "asking LLM to synthesize risk factors"))
        draft = llm_json(model, system, user, _LLMFundamentalDraft)
        if draft is not None:
            discarded = 0
            for rf in draft.risk_factors[:8]:
                citations: list[Citation] = []
                for cited in rf.citation_chunk_ids:
                    resolved = _resolve_chunk_id(cited, chunks_by_id, index_to_id)
                    if resolved is None:
                        discarded += 1
                        continue
                    citations.append(_citation_from_chunk(chunks_by_id[resolved]))
                title = rf.title.strip()[:120] or "Unspecified risk"
                detail = rf.detail.strip() or title
                risk_factors.append(
                    RiskFactor(title=title, detail=detail, severity=rf.severity, citations=citations)
                )
            summary = draft.summary.strip()
            if discarded:
                warning = f"discarded {discarded} hallucinated citation id(s) from the LLM output"
                warnings.append(warning)
                events.append(_event("warning", warning))
            built = bool(summary or risk_factors)
        if not built:
            warnings.append("LLM structured output failed; using deterministic fallback")
            events.append(_event("warning", warnings[-1]))

    if not built:
        summary, risk_factors = _mock_report_parts(
            ticker, theme_hits, chunks_by_id, len(retrieved_ids)
        )

    report = FundamentalReport(
        ticker=ticker,
        summary=summary,
        risk_factors=risk_factors,
        retrieved_chunk_ids=retrieved_ids,
        warnings=warnings,
    )
    events.append(
        _event(
            "message",
            f"identified {len(risk_factors)} risk factor(s) from "
            f"{len(retrieved_ids)} retrieved chunks",
        )
    )
    return report, events
