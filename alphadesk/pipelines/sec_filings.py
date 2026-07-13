"""SEC EDGAR filings pipeline: download -> clean -> section split -> chunk -> Qdrant.

Respects SEC fair-use policy: every request sends the configured descriptive
User-Agent, sleeps 0.3s between requests, and retries once on 429/5xx.
"""
from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Any

import warnings

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Some EDGAR primary documents are inline-XBRL (XML-flavoured); lxml's HTML
# parser handles them fine, so silence bs4's advisory.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from alphadesk import db, vectorstore
from alphadesk.config import get_settings

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{doc}"

MAX_CHUNKS_PER_FILING = 500
_REQUEST_PAUSE_S = 0.3
_MAX_ATTEMPTS = 2

# Canonical titles for common 10-K/10-Q items (used when heading text is noisy).
_ITEM_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Selected Financial Data",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9A": "Controls and Procedures",
}

_ITEM_RE = re.compile(
    r"^\s*item\s+(\d{1,2}[a-z]?)\s*[.:\-]?\s*([^\n]{0,100})",
    re.IGNORECASE | re.MULTILINE,
)
_PRIORITY_RE = re.compile(
    r"risk factors|management's discussion|md&a|item 1a\b|item 7\b",
    re.IGNORECASE,
)


def _get(url: str) -> requests.Response:
    """GET with SEC fair-use headers, a 0.3s pause, and a small retry on 429/5xx."""
    headers = {
        "User-Agent": get_settings().sec_user_agent,
        "Accept-Encoding": "gzip, deflate",
    }
    last_error = ""
    for attempt in range(_MAX_ATTEMPTS):
        time.sleep(_REQUEST_PAUSE_S)
        try:
            resp = requests.get(url, headers=headers, timeout=30)
        except requests.RequestException as exc:
            last_error = f"network error: {exc}"
            if attempt + 1 < _MAX_ATTEMPTS:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise RuntimeError(
                f"EDGAR request failed for {url} ({last_error}). "
                "Check network connectivity and proxy settings."
            ) from exc
        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            if attempt + 1 < _MAX_ATTEMPTS:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(
                f"EDGAR request failed for {url} ({last_error} after "
                f"{_MAX_ATTEMPTS} attempts). SEC is rate limiting; wait and retry, "
                "and ensure SEC_USER_AGENT contains a real contact address."
            )
        if not resp.ok:
            raise RuntimeError(f"EDGAR request failed for {url} (HTTP {resp.status_code}).")
        return resp
    raise RuntimeError(f"EDGAR request failed for {url} ({last_error}).")


@lru_cache(maxsize=1)
def _company_tickers() -> dict[str, Any]:
    """Fetch and cache the SEC ticker -> CIK mapping payload."""
    try:
        return _get(COMPANY_TICKERS_URL).json()
    except ValueError as exc:
        raise RuntimeError(
            f"Could not parse {COMPANY_TICKERS_URL} as JSON: {exc}."
        ) from exc


def get_cik(ticker: str) -> int:
    """Resolve a ticker symbol to its SEC CIK number (case-insensitive)."""
    want = ticker.strip().upper()
    for entry in _company_tickers().values():
        if str(entry.get("ticker", "")).upper() == want:
            return int(entry["cik_str"])
    raise ValueError(
        f"Unknown ticker {ticker!r}: not found in SEC company_tickers.json. "
        "Use the primary-exchange symbol as listed on EDGAR (e.g. BRK-B)."
    )


def list_filings(cik: int, forms: tuple[str, ...], max_filings: int) -> list[dict[str, str]]:
    """Return the newest `max_filings` filings of the given form types.

    Each item has keys: form, accession, filing_date, primary_document.
    """
    try:
        data = _get(SUBMISSIONS_URL.format(cik=cik)).json()
    except ValueError as exc:
        raise RuntimeError(f"Could not parse EDGAR submissions JSON for CIK {cik}: {exc}.") from exc
    recent = data.get("filings", {}).get("recent", {})
    wanted = {f.upper() for f in forms}
    out: list[dict[str, str]] = []
    rows = zip(
        recent.get("form", []),
        recent.get("accessionNumber", []),
        recent.get("filingDate", []),
        recent.get("primaryDocument", []),
    )
    for form, accession, filing_date, doc in rows:
        if str(form).upper() in wanted and doc:
            out.append(
                {
                    "form": str(form),
                    "accession": str(accession),
                    "filing_date": str(filing_date),
                    "primary_document": str(doc),
                }
            )
            if len(out) >= max_filings:
                break
    return out


def _extract_text(html: str) -> str:
    """Strip a filing's HTML to clean plain text.

    Removes script/style tags and table-of-contents-style tables (many "Item N"
    references packed together), then collapses whitespace.
    """
    soup = BeautifulSoup(html, features="lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for table in soup.find_all("table"):
        table_text = table.get_text(" ", strip=True)
        if len(table_text) < 4000 and len(re.findall(r"\bitem\s+\d", table_text, re.IGNORECASE)) >= 5:
            table.decompose()
    text = soup.get_text("\n")
    text = text.replace("\xa0", " ")
    # Normalize curly quotes (u+2018/2019/201c/201d) to ASCII equivalents.
    for src, dst in ((chr(8217), "'"), (chr(8216), "'"), (chr(8220), '"'), (chr(8221), '"')):
        text = text.replace(src, dst)
    # Bullets (u+2022, private-use ), dashes and stray replacement chars.
    for src, dst in (
        (chr(8226), "- "), (chr(61623), "- "), (chr(8211), "-"), (chr(8212), "--"),
        (chr(65533), " "),
    ):
        text = text.replace(src, dst)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Best-effort split into (section_name, body) pairs on ITEM headings.

    Falls back to a single ("full document", text) section when detection fails.
    """
    matches = list(_ITEM_RE.finditer(text))
    if len(matches) < 2:
        return [("full document", text)]
    sections: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(body) < 200:  # table-of-contents residue or bare cross-reference
            continue
        item_no = m.group(1).upper()
        title = _ITEM_TITLES.get(item_no) or re.sub(r"[\s.\d]+$", "", m.group(2).strip())[:60]
        name = f"Item {item_no} {title}".strip() if title else f"Item {item_no}"
        sections.append((name, body))
    return sections or [("full document", text)]


def _chunk_sections(
    sections: list[tuple[str, str]],
    max_chunks: int = MAX_CHUNKS_PER_FILING,
) -> tuple[list[str], list[str]]:
    """Chunk sections, capping total chunks and prioritizing Risk Factors / MD&A."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1600, chunk_overlap=200)
    order = sorted(
        range(len(sections)),
        key=lambda i: (0 if _PRIORITY_RE.search(sections[i][0]) else 1, i),
    )
    chunks: list[str] = []
    names: list[str] = []
    for i in order:
        name, body = sections[i]
        for piece in splitter.split_text(body):
            if len(chunks) >= max_chunks:
                return chunks, names
            chunks.append(piece)
            names.append(name)
    return chunks, names


def ingest_filings(
    ticker: str,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
    max_filings: int = 2,
) -> int:
    """Download recent EDGAR filings for `ticker`, chunk them, store in Qdrant.

    Returns the total number of chunks stored across all filings.
    """
    tk = ticker.strip().upper()
    cik = get_cik(tk)
    filings = list_filings(cik, forms, max_filings)
    if not filings:
        print(f"[sec_filings] No {'/'.join(forms)} filings found for {tk} (CIK {cik}).")
        return 0

    total = 0
    for filing in filings:
        accession = filing["accession"]
        url = ARCHIVE_URL.format(
            cik=cik, accession=accession.replace("-", ""), doc=filing["primary_document"]
        )
        try:
            resp = _get(url)
            # EDGAR serves UTF-8 but rarely sends a charset header, which makes
            # requests fall back to ISO-8859-1 and mangle bullets/quotes.
            html = resp.content.decode(resp.encoding or "utf-8", errors="replace") \
                if resp.encoding and "charset" in resp.headers.get("Content-Type", "").lower() \
                else resp.content.decode("utf-8", errors="replace")
        except RuntimeError as exc:
            print(f"[sec_filings] WARNING: skipping {filing['form']} {accession} for {tk}: {exc}")
            continue
        text = _extract_text(html)
        if len(text) < 500:
            print(f"[sec_filings] WARNING: {filing['form']} {accession} for {tk} "
                  "produced almost no text after cleaning; skipping.")
            continue
        chunks, section_names = _chunk_sections(_split_sections(text))
        if not chunks:
            print(f"[sec_filings] WARNING: no chunks produced for {filing['form']} "
                  f"{accession} ({tk}); skipping.")
            continue
        source = f"{filing['form']} filed {filing['filing_date']} ({accession})"
        n = vectorstore.upsert_chunks(
            tk,
            doc_type=filing["form"],
            source=source,
            chunks=chunks,
            filed_at=filing["filing_date"],
            sections=section_names,
        )
        db.log_ingestion("sec_filings", tk, n)
        total += n
        print(f"[sec_filings] {tk}: stored {n} chunks from {source}.")
    return total
