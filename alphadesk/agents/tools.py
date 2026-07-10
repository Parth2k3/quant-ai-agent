"""Shared tools used by the analyst agents.

- :func:`vector_search`: semantic search over indexed filings (Qdrant).
- :func:`execute_sql`: guarded read-only SQL against the price warehouse.
- :func:`fetch_news`: merged yfinance + Yahoo RSS headlines, network-safe.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

from alphadesk import db, vectorstore
from alphadesk.config import get_settings

_YAHOO_RSS_URL = (
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
)
_HTTP_TIMEOUT = 10.0
_TAG_RE = re.compile(r"<[^>]+>")


def vector_search(query: str, ticker: Optional[str] = None, top_k: Optional[int] = None) -> list[dict]:
    """Semantic search over the filings vector store.

    ``top_k`` defaults to ``settings.rag_top_k``. Returns the raw hit dicts
    from :func:`alphadesk.vectorstore.search`
    (id/score/text/source/section/doc_type/filed_at).
    """
    if top_k is None:
        top_k = get_settings().rag_top_k
    return vectorstore.search(query, ticker=ticker, top_k=top_k)


def execute_sql(sql: str) -> pd.DataFrame:
    """Execute a single read-only SELECT via the db guardrail layer.

    Raises ``alphadesk.db.UnsafeSQLError`` for non-SELECT statements and
    propagates engine errors so callers can feed them back to the model.
    """
    return db.run_readonly_sql(sql)


# --------------------------------------------------------------------------- #
# News fetching                                                                #
# --------------------------------------------------------------------------- #
def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_epoch(value: Any) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _parse_iso(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return _to_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))
    except ValueError:
        return None


def _strip_html(text: str) -> str:
    return _TAG_RE.sub(" ", text or "").replace("&nbsp;", " ").strip()


def _normalized_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _parse_yfinance_item(item: Any) -> Optional[dict]:
    """Parse one yfinance news item; handles both the legacy flat schema and
    the newer nested ``{"content": {...}}`` schema."""
    if not isinstance(item, dict):
        return None
    content = item.get("content")
    if isinstance(content, dict):
        title = str(content.get("title") or "").strip()
        summary = str(content.get("summary") or content.get("description") or "").strip()
        provider = content.get("provider")
        publisher = ""
        if isinstance(provider, dict):
            publisher = str(provider.get("displayName") or "")
        link = ""
        for key in ("canonicalUrl", "clickThroughUrl"):
            url_obj = content.get(key)
            if isinstance(url_obj, dict) and url_obj.get("url"):
                link = str(url_obj["url"])
                break
        published = _parse_iso(content.get("pubDate")) or _parse_iso(content.get("displayTime"))
    else:
        title = str(item.get("title") or "").strip()
        publisher = str(item.get("publisher") or "")
        link = str(item.get("link") or "")
        published = _parse_epoch(item.get("providerPublishTime"))
        summary = str(item.get("summary") or "").strip()
    if not title:
        return None
    return {
        "title": title,
        "publisher": publisher,
        "link": link,
        "published": published,
        "summary": _strip_html(summary),
    }


def _fetch_yfinance_news(ticker: str, max_items: int) -> list[dict]:
    try:
        import yfinance as yf

        raw = yf.Ticker(ticker).news or []
    except Exception:
        return []
    items: list[dict] = []
    for entry in raw[: max_items * 2]:
        parsed = _parse_yfinance_item(entry)
        if parsed is not None:
            items.append(parsed)
    return items


def _fetch_rss_news(ticker: str, max_items: int) -> list[dict]:
    try:
        import feedparser
        import requests

        resp = requests.get(
            _YAHOO_RSS_URL.format(ticker=ticker),
            timeout=_HTTP_TIMEOUT,
            headers={"User-Agent": get_settings().sec_user_agent},
        )
        resp.raise_for_status()
        feed = feedparser.parse(resp.content)
    except Exception:
        return []
    items: list[dict] = []
    for entry in list(getattr(feed, "entries", []))[: max_items * 2]:
        title = str(entry.get("title") or "").strip()
        if not title:
            continue
        published = None
        parsed_time = entry.get("published_parsed") or entry.get("updated_parsed")
        if parsed_time is not None:
            try:
                published = datetime(*parsed_time[:6], tzinfo=timezone.utc)
            except (TypeError, ValueError):
                published = None
        items.append(
            {
                "title": title,
                "publisher": str(entry.get("source", {}).get("title") or "Yahoo Finance"),
                "link": str(entry.get("link") or ""),
                "published": published,
                "summary": _strip_html(str(entry.get("summary") or "")),
            }
        )
    return items


def fetch_news(ticker: str, max_items: int = 20) -> list[dict]:
    """Fetch recent headlines for *ticker* from yfinance and Yahoo RSS.

    Returns a list of dicts with keys ``title``, ``publisher``, ``link``,
    ``published`` (timezone-aware datetime or None) and ``summary``, deduped
    by normalized title, newest first, capped at *max_items*. Network
    failures never raise: an empty list is returned and the caller warns.
    """
    ticker = ticker.strip().upper()
    try:
        merged = _fetch_yfinance_news(ticker, max_items) + _fetch_rss_news(ticker, max_items)
    except Exception:
        return []
    seen: set[str] = set()
    unique: list[dict] = []
    for item in merged:
        key = _normalized_title(item["title"])
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    unique.sort(key=lambda it: it["published"] or epoch, reverse=True)
    return unique[:max_items]
